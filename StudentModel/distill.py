"""
BERT (teacher) -> MobileBERT (student) bilgi distilasyonu.

Teacher: ../TeacherModel/BERT-Phishing-Email-Model
Student: google/mobilebert-uncased uzerinden 2-sinifli MobileBertForSequenceClassification

Kayip: alpha * CE(student, hard_label) + (1-alpha) * T^2 * KL(softmax(student/T) || softmax(teacher/T))
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm

from datasets import load_dataset
from transformers import (
    BertForSequenceClassification,
    BertTokenizerFast,
    MobileBertForSequenceClassification,
    MobileBertTokenizerFast,
    get_linear_schedule_with_warmup,
)
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
)


ROOT = Path(__file__).parent.resolve()
TEACHER_DIR = (ROOT.parent / "TeacherModel" / "BERT-Phishing-Email-Model").resolve()
DEFAULT_STUDENT_DIR = ROOT / "mobilebert-phishing"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="BERT -> MobileBERT distilasyonu")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--eval_batch_size", type=int, default=16)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--warmup_ratio", type=float, default=0.1)
    p.add_argument("--max_length", type=int, default=256)
    p.add_argument("--temperature", type=float, default=2.0,
                   help="Distilasyon sicakligi (T).")
    p.add_argument("--alpha", type=float, default=0.5,
                   help="Hard CE kaybinin agirligi. (1-alpha) soft KL kaybina gider.")
    p.add_argument("--max_train_samples", type=int, default=None,
                   help="Hizli deneme icin egitim verisini sinirlandir.")
    p.add_argument("--max_eval_samples", type=int, default=None)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num_workers", type=int, default=0)
    p.add_argument("--output_dir", type=str, default=str(DEFAULT_STUDENT_DIR))
    p.add_argument("--student_init", type=str, default="google/mobilebert-uncased",
                   help="MobileBERT baslangic checkpoint'i.")
    p.add_argument("--teacher_dir", type=str, default=str(TEACHER_DIR))
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--log_every", type=int, default=50)
    return p.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# Veri
# ---------------------------------------------------------------------------

LABEL2ID = {"Safe Email": 0, "Phishing Email": 1}


def normalize_label(value) -> int | None:
    """Veri kumesi farkli sutun isimleri/etiketleri kullanabilir; tek noktada cevir."""
    if value is None:
        return None
    if isinstance(value, (int, np.integer)):
        return int(value)
    s = str(value).strip().lower()
    if s in {"phishing email", "phishing", "1", "spam", "fraud"}:
        return 1
    if s in {"safe email", "safe", "0", "ham", "legitimate", "not phishing"}:
        return 0
    return None


def find_text_field(example: dict) -> str | None:
    for key in ("Email Text", "email_text", "text", "body", "Email"):
        if key in example and example[key] is not None:
            return key
    return None


def find_label_field(example: dict) -> str | None:
    for key in ("Email Type", "label", "labels", "category"):
        if key in example:
            return key
    return None


class DualTokenizedDataset(Dataset):
    """Her ornegi hem teacher hem de student tokenizerlariyla onceden encode eder.

    Boylece training loop'unda iki forward pass icin gerekli inputlar ayni
    indeksten cekilebilir; ek tokenize maliyeti olmaz.
    """

    def __init__(
        self,
        records: list[tuple[str, int]],
        teacher_tokenizer,
        student_tokenizer,
        max_length: int,
    ) -> None:
        self.records = records
        self.teacher_tokenizer = teacher_tokenizer
        self.student_tokenizer = student_tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.records)

    def _encode(self, tokenizer, text: str) -> dict:
        enc = tokenizer(
            text,
            truncation=True,
            max_length=self.max_length,
            padding="max_length",
            return_tensors="pt",
        )
        return {k: v.squeeze(0) for k, v in enc.items()}

    def __getitem__(self, idx: int) -> dict:
        text, label = self.records[idx]
        teacher_enc = self._encode(self.teacher_tokenizer, text)
        student_enc = self._encode(self.student_tokenizer, text)
        item = {
            "label": torch.tensor(label, dtype=torch.long),
        }
        for k, v in teacher_enc.items():
            item[f"teacher_{k}"] = v
        for k, v in student_enc.items():
            item[f"student_{k}"] = v
        return item


def load_phishing_records(seed: int) -> tuple[list, list]:
    """Hugging Face'den phishing email dataset'ini yukle ve [(text, label), ...] olarak don."""
    ds = load_dataset("zefang-liu/phishing-email-dataset")

    if "train" in ds and "test" in ds:
        train_split, eval_split = ds["train"], ds["test"]
    else:
        base = ds["train"] if "train" in ds else next(iter(ds.values()))
        split = base.train_test_split(test_size=0.1, seed=seed)
        train_split, eval_split = split["train"], split["test"]

    def to_records(split) -> list[tuple[str, int]]:
        sample = split[0] if len(split) else {}
        text_field = find_text_field(sample) or "Email Text"
        label_field = find_label_field(sample) or "Email Type"
        out: list[tuple[str, int]] = []
        for row in split:
            text = row.get(text_field)
            label_raw = row.get(label_field)
            label = normalize_label(label_raw)
            if not text or label is None:
                continue
            out.append((str(text), label))
        return out

    return to_records(train_split), to_records(eval_split)


# ---------------------------------------------------------------------------
# Egitim
# ---------------------------------------------------------------------------

def distillation_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    labels: torch.Tensor,
    temperature: float,
    alpha: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    hard_loss = F.cross_entropy(student_logits, labels)
    T = temperature
    soft_loss = F.kl_div(
        F.log_softmax(student_logits / T, dim=-1),
        F.softmax(teacher_logits / T, dim=-1),
        reduction="batchmean",
    ) * (T * T)
    total = alpha * hard_loss + (1.0 - alpha) * soft_loss
    return total, hard_loss.detach(), soft_loss.detach()


@torch.no_grad()
def evaluate(
    student: MobileBertForSequenceClassification,
    teacher: BertForSequenceClassification,
    loader: DataLoader,
    device: torch.device,
) -> dict:
    student.eval()
    all_preds: list[int] = []
    all_labels: list[int] = []
    teacher_agree = 0
    total = 0

    for batch in loader:
        labels = batch["label"].to(device)
        student_inputs = {
            k.replace("student_", ""): v.to(device)
            for k, v in batch.items() if k.startswith("student_")
        }
        teacher_inputs = {
            k.replace("teacher_", ""): v.to(device)
            for k, v in batch.items() if k.startswith("teacher_")
        }
        s_logits = student(**student_inputs).logits
        t_logits = teacher(**teacher_inputs).logits
        s_pred = s_logits.argmax(dim=-1)
        t_pred = t_logits.argmax(dim=-1)
        all_preds.extend(s_pred.cpu().tolist())
        all_labels.extend(labels.cpu().tolist())
        teacher_agree += (s_pred == t_pred).sum().item()
        total += labels.numel()

    acc = accuracy_score(all_labels, all_preds)
    precision, recall, f1, _ = precision_recall_fscore_support(
        all_labels, all_preds, average="binary", zero_division=0,
    )
    return {
        "accuracy": acc,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "teacher_agreement": teacher_agree / max(total, 1),
        "n": total,
    }


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    device = torch.device(
        args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    )
    print(f"[INFO] Cihaz: {device}")
    print(f"[INFO] Teacher: {args.teacher_dir}")
    print(f"[INFO] Student init: {args.student_init}")

    teacher_tok = BertTokenizerFast.from_pretrained(args.teacher_dir)
    teacher = BertForSequenceClassification.from_pretrained(args.teacher_dir).to(device)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad = False

    student_tok = MobileBertTokenizerFast.from_pretrained(args.student_init)
    student = MobileBertForSequenceClassification.from_pretrained(
        args.student_init,
        num_labels=2,
        id2label={0: "Safe Email", 1: "Phishing Email"},
        label2id=LABEL2ID,
    ).to(device)

    n_teacher = sum(p.numel() for p in teacher.parameters())
    n_student = sum(p.numel() for p in student.parameters())
    print(
        f"[INFO] Teacher parametre: {n_teacher / 1e6:.1f}M | "
        f"Student parametre: {n_student / 1e6:.1f}M | "
        f"Sikistirma: {n_teacher / max(n_student, 1):.2f}x"
    )

    print("[INFO] Veri kumesi yukleniyor...")
    train_records, eval_records = load_phishing_records(args.seed)
    print(f"[INFO] Train: {len(train_records)} | Eval: {len(eval_records)}")

    if args.max_train_samples is not None:
        train_records = train_records[: args.max_train_samples]
    if args.max_eval_samples is not None:
        eval_records = eval_records[: args.max_eval_samples]

    train_ds = DualTokenizedDataset(train_records, teacher_tok, student_tok, args.max_length)
    eval_ds = DualTokenizedDataset(eval_records, teacher_tok, student_tok, args.max_length)

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )
    eval_loader = DataLoader(
        eval_ds,
        batch_size=args.eval_batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )

    optimizer = torch.optim.AdamW(
        student.parameters(), lr=args.lr, weight_decay=args.weight_decay,
    )
    total_steps = max(len(train_loader) * args.epochs, 1)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(total_steps * args.warmup_ratio),
        num_training_steps=total_steps,
    )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    history: list[dict] = []

    global_step = 0
    t0 = time.time()
    for epoch in range(args.epochs):
        student.train()
        running = {"total": 0.0, "hard": 0.0, "soft": 0.0, "n": 0}
        pbar = tqdm(train_loader, desc=f"epoch {epoch + 1}/{args.epochs}")
        for batch in pbar:
            labels = batch["label"].to(device)
            student_inputs = {
                k.replace("student_", ""): v.to(device)
                for k, v in batch.items() if k.startswith("student_")
            }
            teacher_inputs = {
                k.replace("teacher_", ""): v.to(device)
                for k, v in batch.items() if k.startswith("teacher_")
            }

            with torch.no_grad():
                t_logits = teacher(**teacher_inputs).logits

            s_logits = student(**student_inputs).logits
            loss, hard, soft = distillation_loss(
                s_logits, t_logits, labels,
                temperature=args.temperature, alpha=args.alpha,
            )

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            bs = labels.size(0)
            running["total"] += loss.item() * bs
            running["hard"] += hard.item() * bs
            running["soft"] += soft.item() * bs
            running["n"] += bs
            global_step += 1

            if global_step % args.log_every == 0:
                pbar.set_postfix({
                    "loss": f"{running['total'] / running['n']:.4f}",
                    "hard": f"{running['hard'] / running['n']:.4f}",
                    "soft": f"{running['soft'] / running['n']:.4f}",
                })

        metrics = evaluate(student, teacher, eval_loader, device)
        elapsed = time.time() - t0
        print(
            f"[EPOCH {epoch + 1}] loss={running['total'] / max(running['n'], 1):.4f} "
            f"acc={metrics['accuracy']:.4f} f1={metrics['f1']:.4f} "
            f"agree={metrics['teacher_agreement']:.4f} elapsed={elapsed:.1f}s"
        )
        history.append({
            "epoch": epoch + 1,
            "train_loss": running["total"] / max(running["n"], 1),
            "eval": metrics,
        })

    student.save_pretrained(output_dir)
    student_tok.save_pretrained(output_dir)

    meta = {
        "teacher_dir": str(Path(args.teacher_dir).resolve()),
        "student_init": args.student_init,
        "params_teacher_M": round(n_teacher / 1e6, 2),
        "params_student_M": round(n_student / 1e6, 2),
        "compression_ratio": round(n_teacher / max(n_student, 1), 2),
        "training_args": vars(args),
        "history": history,
    }
    (output_dir / "distillation_meta.json").write_text(
        json.dumps(meta, indent=2), encoding="utf-8",
    )

    print(f"[OK] Student model kaydedildi: {output_dir}")


if __name__ == "__main__":
    main()
