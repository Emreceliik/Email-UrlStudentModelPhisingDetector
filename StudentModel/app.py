"""
MobileBERT Student Phishing E-Posta Siniflandirici - Gradio Arayuzu

Yerel student model dizininden (mobilebert-phishing/) yukler.
Istege bagli olarak teacher model ile yan yana karsilastirir.
"""

from __future__ import annotations

import os
import time
from pathlib import Path

import gradio as gr
import pandas as pd
import torch
import torch.nn.functional as F
from transformers import (
    BertForSequenceClassification,
    BertTokenizerFast,
    MobileBertForSequenceClassification,
    MobileBertTokenizerFast,
)

from examples import (
    BATCH_EXAMPLE_TEXT,
    LEGITIMATE_EXAMPLES,
    PHISHING_EXAMPLES,
    SINGLE_EXAMPLES,
)


ROOT = Path(__file__).parent.resolve()
STUDENT_DIR = ROOT / "mobilebert-phishing"
TEACHER_DIR = (ROOT.parent / "TeacherModel" / "BERT-Phishing-Email-Model").resolve()

MAX_LENGTH = 256
ID2NAME = {0: "Guvenli", 1: "Phishing"}


# ---------------------------------------------------------------------------
# Model yukleme
# ---------------------------------------------------------------------------

def _device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_student():
    if not STUDENT_DIR.exists():
        raise FileNotFoundError(
            f"Student model bulunamadi: {STUDENT_DIR}\n"
            "Once `python distill.py` ile distilasyonu calistirip modeli kaydedin."
        )
    device = _device()
    tok = MobileBertTokenizerFast.from_pretrained(str(STUDENT_DIR))
    model = MobileBertForSequenceClassification.from_pretrained(str(STUDENT_DIR))
    model.to(device).eval()
    return tok, model, device


def load_teacher():
    """Teacher modeli istege bagli olarak yukler (karsilastirma sekmesi icin)."""
    if not TEACHER_DIR.exists():
        return None
    device = _device()
    tok = BertTokenizerFast.from_pretrained(str(TEACHER_DIR))
    model = BertForSequenceClassification.from_pretrained(str(TEACHER_DIR))
    model.to(device).eval()
    return tok, model, device


STUDENT_TOK, STUDENT_MODEL, DEVICE = load_student()
DEVICE_STR = str(DEVICE).upper()
N_PARAMS_STUDENT = sum(p.numel() for p in STUDENT_MODEL.parameters())

print(f"[INFO] Cihaz: {DEVICE_STR}")
print(f"[INFO] Student parametre sayisi: {N_PARAMS_STUDENT / 1e6:.2f}M")

TEACHER_BUNDLE = None


def get_teacher():
    global TEACHER_BUNDLE
    if TEACHER_BUNDLE is None:
        loaded = load_teacher()
        if loaded is None:
            return None
        TEACHER_BUNDLE = loaded
        n = sum(p.numel() for p in loaded[1].parameters())
        print(f"[INFO] Teacher yuklendi. Parametre: {n / 1e6:.2f}M")
    return TEACHER_BUNDLE


# ---------------------------------------------------------------------------
# Tahmin yardimcilari
# ---------------------------------------------------------------------------

def _predict(model, tok, device, text: str, max_length: int = MAX_LENGTH):
    enc = tok(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=max_length,
    )
    enc = {k: v.to(device) for k, v in enc.items()}
    with torch.no_grad():
        logits = model(**enc).logits
        probs = F.softmax(logits, dim=-1)[0].cpu().tolist()
    return {"Guvenli": float(probs[0]), "Phishing": float(probs[1])}


def predict_student(text: str) -> dict:
    return _predict(STUDENT_MODEL, STUDENT_TOK, DEVICE, text)


def predict_teacher(text: str) -> dict | None:
    bundle = get_teacher()
    if bundle is None:
        return None
    tok, model, device = bundle
    return _predict(model, tok, device, text, max_length=512)


# ---------------------------------------------------------------------------
# Token-bazli aciklama (occlusion attribution)
# ---------------------------------------------------------------------------

def token_attribution(text: str, max_length: int = MAX_LENGTH):
    """Her tokeni [MASK] ile degistirip phishing olasiligindaki dususu olcer."""
    enc = STUDENT_TOK(
        text,
        return_tensors="pt",
        return_offsets_mapping=True,
        truncation=True,
        max_length=max_length,
    )
    input_ids = enc["input_ids"].to(DEVICE)
    attention_mask = enc["attention_mask"].to(DEVICE)
    offsets = enc["offset_mapping"][0].tolist()
    n = input_ids.shape[1]

    with torch.no_grad():
        base = F.softmax(
            STUDENT_MODEL(input_ids=input_ids, attention_mask=attention_mask).logits,
            dim=-1,
        )[0]
        base_phish = float(base[1].item())

    mask_id = STUDENT_TOK.mask_token_id
    masked = input_ids.repeat(n, 1).clone()
    for i in range(n):
        masked[i, i] = mask_id
    masked_attn = attention_mask.repeat(n, 1)

    # Cok uzun e-postalar icin tek seferde degil parcali yap
    chunk = 64
    phish_per_mask: list[float] = []
    with torch.no_grad():
        for s in range(0, n, chunk):
            e = min(s + chunk, n)
            out = STUDENT_MODEL(
                input_ids=masked[s:e],
                attention_mask=masked_attn[s:e],
            ).logits
            probs = F.softmax(out, dim=-1)[:, 1].cpu().tolist()
            phish_per_mask.extend(probs)

    raw = []
    last_end = 0
    for i, (start, end) in enumerate(offsets):
        if start == 0 and end == 0:
            continue
        gap = text[last_end:start] if start > last_end else ""
        seg = text[start:end]
        delta = base_phish - phish_per_mask[i]
        raw.append({"gap": gap, "text": seg, "delta": delta})
        last_end = end
    trailing = text[last_end:] if last_end < len(text) else ""

    deltas = [t["delta"] for t in raw]
    max_abs = max((abs(d) for d in deltas), default=0.0)
    floor = max(max_abs * 0.15, 1e-5)

    segments = []
    for tok in raw:
        if tok["gap"]:
            segments.append((tok["gap"], None))
        d = tok["delta"]
        if abs(d) < floor:
            label = None
        elif d > 0:
            label = "phishing"
        else:
            label = "guvenli"
        segments.append((tok["text"], label))
    if trailing:
        segments.append((trailing, None))

    sorted_pos = sorted(
        [(t["text"], t["delta"]) for t in raw if t["delta"] > 0],
        key=lambda x: x[1], reverse=True,
    )
    sorted_neg = sorted(
        [(t["text"], t["delta"]) for t in raw if t["delta"] < 0],
        key=lambda x: x[1],
    )
    return segments, sorted_pos[:6], sorted_neg[:6]


# ---------------------------------------------------------------------------
# Kart ve aciklama olusturma
# ---------------------------------------------------------------------------

def _decision_card(label_name: str, score: float, elapsed_ms: float, source: str):
    is_phish = label_name == "Phishing"
    bg = "#fdecea" if is_phish else "#e8f0fe"
    border = "#c5221f" if is_phish else "#1a73e8"
    txt = "#a50e0e" if is_phish else "#174ea6"
    return f"""
    <div style="padding:16px;border-radius:10px;background:{bg};
                border-left:4px solid {border};
                font-family:-apple-system,Segoe UI,Roboto,sans-serif;">
        <div style="font-size:11px;color:#5f6368;letter-spacing:.04em;
                    text-transform:uppercase;margin-bottom:6px;">{source}</div>
        <div style="font-size:20px;font-weight:600;color:{txt};">{label_name}</div>
        <div style="margin-top:8px;font-size:13px;color:#3c4043;">
            Guven: <b>{score:.4f}</b> &nbsp;|&nbsp;
            Sure: <b>{elapsed_ms:.1f} ms</b> &nbsp;|&nbsp;
            Cihaz: <b>{DEVICE_STR}</b>
        </div>
    </div>
    """


def _build_explanation(probs, top_phish, top_safe) -> str:
    pred_id = 1 if probs["Phishing"] >= probs["Guvenli"] else 0
    pred_name = ID2NAME[pred_id]
    pred_score = probs["Phishing"] if pred_id == 1 else probs["Guvenli"]

    def fmt(d: float) -> str:
        if abs(d) >= 0.001:
            return f"{d:+.4f}"
        return f"{d:+.2e}"

    lines = [f"### Karar: **{pred_name}** ({pred_score:.2%})", ""]
    lines.append("**Modeli phishing tarafa iten parcalar**")
    if top_phish:
        for t, d in top_phish:
            lines.append(f"- `{t}` &nbsp; (etki {fmt(d)})")
    else:
        lines.append("- Belirgin bir parca bulunamadi.")

    lines.append("")
    lines.append("**Modeli guvenli tarafa iten parcalar**")
    if top_safe:
        for t, d in top_safe:
            lines.append(f"- `{t}` &nbsp; (etki {fmt(d)})")
    else:
        lines.append("- Belirgin bir parca bulunamadi.")

    lines.append("")
    lines.append(
        "_Not: Etki degerleri occlusion yontemiyle hesaplandi: token "
        "[MASK] ile degistirildiginde phishing olasiliginin ne kadar dustugunu "
        "(pozitif = phishing'e iten) gosterir._"
    )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# UI fonksiyonlari
# ---------------------------------------------------------------------------

def classify_single(text: str, with_teacher: bool):
    if not text or not text.strip():
        warn = "<div style='padding:14px;color:#a50e0e;'>Lutfen e-posta metnini girin.</div>"
        return warn, {}, "", [], "", ""

    text = text.strip()
    t0 = time.perf_counter()
    probs = predict_student(text)
    s_elapsed = (time.perf_counter() - t0) * 1000

    pred_id = 1 if probs["Phishing"] >= probs["Guvenli"] else 0
    pred_name = ID2NAME[pred_id]
    pred_score = probs["Phishing"] if pred_id == 1 else probs["Guvenli"]
    student_card = _decision_card(pred_name, pred_score, s_elapsed, "Student (MobileBERT)")
    summary = f"Student: {pred_name} ({pred_score:.4f}) | {s_elapsed:.1f} ms"

    segments, top_phish, top_safe = token_attribution(text)
    explanation = _build_explanation(probs, top_phish, top_safe)

    teacher_card_html = ""
    if with_teacher:
        bundle = get_teacher()
        if bundle is None:
            teacher_card_html = (
                "<div style='padding:14px;color:#5f6368;'>Teacher dizini bulunamadi"
                f" ({TEACHER_DIR}).</div>"
            )
        else:
            t1 = time.perf_counter()
            t_probs = predict_teacher(text)
            t_elapsed = (time.perf_counter() - t1) * 1000
            t_pid = 1 if t_probs["Phishing"] >= t_probs["Guvenli"] else 0
            t_name = ID2NAME[t_pid]
            t_score = t_probs["Phishing"] if t_pid == 1 else t_probs["Guvenli"]
            teacher_card_html = _decision_card(
                t_name, t_score, t_elapsed, "Teacher (BERT-base)"
            )
            summary += f"  ||  Teacher: {t_name} ({t_score:.4f}) | {t_elapsed:.1f} ms"

    return student_card, probs, summary, segments, explanation, teacher_card_html


def classify_batch(text: str):
    cols = ["E-posta (kisa)", "Tahmin", "Guvenli (%)", "Phishing (%)", "Sure (ms)"]
    if not text or not text.strip():
        return pd.DataFrame(columns=cols)

    blocks = [b.strip() for b in text.split("\n---\n") if b.strip()]
    if len(blocks) <= 1:
        blocks = [b.strip() for b in text.split("\n\n") if b.strip()]

    rows = []
    for block in blocks:
        t0 = time.perf_counter()
        probs = predict_student(block)
        elapsed_ms = (time.perf_counter() - t0) * 1000
        good = probs["Guvenli"]
        fish = probs["Phishing"]
        pred = "Phishing" if fish >= good else "Guvenli"
        snippet = block.replace("\n", " ")
        if len(snippet) > 90:
            snippet = snippet[:87] + "..."
        rows.append({
            "E-posta (kisa)": snippet,
            "Tahmin": pred,
            "Guvenli (%)": round(good * 100, 2),
            "Phishing (%)": round(fish * 100, 2),
            "Sure (ms)": round(elapsed_ms, 1),
        })
    return pd.DataFrame(rows, columns=cols)


# ---------------------------------------------------------------------------
# Gradio Blocks
# ---------------------------------------------------------------------------

CSS = """
.gradio-container { max-width: 1200px !important; margin: 0 auto; }
#title h1 { margin-bottom: 4px; }
footer { visibility: hidden; }
"""

INFO_MD = f"""
### MobileBERT Phishing E-Posta Student Modeli

- **Mimari:** MobileBertForSequenceClassification (24 layer, hidden=512, bottleneck)
- **Parametre sayisi:** {N_PARAMS_STUDENT / 1e6:.2f}M
- **Etiketler:** `0 -> Guvenli (Safe Email)`, `1 -> Phishing (Phishing Email)`
- **Egitim yontemi:** Knowledge Distillation
  - Teacher: `BERT-base-uncased` fine-tuned (`../TeacherModel/BERT-Phishing-Email-Model`)
  - Kayip: `alpha * CE(student, label) + (1-alpha) * T^2 * KL(student/T || teacher/T)`
- **Veri kumesi:** [zefang-liu/phishing-email-dataset](https://huggingface.co/datasets/zefang-liu/phishing-email-dataset)
- **Yukleme:** Bu arayuz student modeli yerel `mobilebert-phishing/` dizininden yukler.

#### Aciklama nasil uretiliyor?
Token-bazli **occlusion attribution**: e-posta tokenize edilir; her token tek tek
`[MASK]` ile degistirilip yeniden skor hesaplanir. Phishing olasiligindaki dusus
o tokenin phishing karari icindeki katkisidir. Pozitif etkiler kirmizi (phishing
yonlu), negatif etkiler yesil (guvenli yonlu) olarak vurgulanir.

#### Egitimi calistirmak
```bash
pip install -r requirements.txt
python distill.py --epochs 3 --batch_size 8 --max_length 256
python app.py
```
"""


with gr.Blocks(title="MobileBERT Phishing E-Posta Siniflandirici") as demo:
    gr.Markdown(
        f"""
# MobileBERT Phishing E-Posta Siniflandirici (Student)
BERT teacher modelinden distile edilmis MobileBERT student modeli. Cihaz: **{DEVICE_STR}** | Parametre: **{N_PARAMS_STUDENT / 1e6:.2f}M**.
        """,
        elem_id="title",
    )

    with gr.Tab("Tek E-Posta"):
        with gr.Row():
            with gr.Column(scale=2):
                text_in = gr.Textbox(
                    label="E-posta metni",
                    placeholder="E-postanin govde metnini buraya yapistirin...",
                    lines=12,
                )
                teacher_chk = gr.Checkbox(
                    label="Teacher (BERT) modeli ile karsilastir",
                    value=False,
                )
                with gr.Row():
                    run_btn = gr.Button("Siniflandir", variant="primary")
                    clear_btn = gr.Button("Temizle")
                summary_box = gr.Textbox(label="Ozet", interactive=False)
                score_label = gr.Label(num_top_classes=2, label="Sinif olasiliklari (Student)")

            with gr.Column(scale=3):
                student_html = gr.HTML(label="Student karari")
                teacher_html = gr.HTML(label="Teacher karari (opsiyonel)")
                tokens_view = gr.HighlightedText(
                    label="Token bazli katki (kirmizi: phishing, yesil: guvenli)",
                    combine_adjacent=True,
                    show_legend=True,
                    color_map={"phishing": "#fdecea", "guvenli": "#e6f4ea"},
                )
                explanation_md = gr.Markdown(label="Aciklama")

        gr.Examples(
            examples=SINGLE_EXAMPLES,
            inputs=[text_in],
            label="Hazir test ornekleri (ilk 5: phishing, sonraki 5: guvenli)",
            examples_per_page=10,
        )

        outputs = [student_html, score_label, summary_box, tokens_view, explanation_md, teacher_html]
        run_btn.click(classify_single, inputs=[text_in, teacher_chk], outputs=outputs)
        clear_btn.click(
            lambda: ("", "", {}, "", [], "", ""),
            outputs=[text_in, student_html, score_label, summary_box, tokens_view, explanation_md, teacher_html],
        )

    with gr.Tab("Toplu Test"):
        gr.Markdown(
            "Birden fazla e-postayi `\\n---\\n` (yeni satirda sadece `---`) ile "
            "ayirin veya bos satirla ayirin. Tum e-postalari tek seferde "
            "siniflandirir."
        )
        batch_in = gr.Textbox(
            label="E-posta listesi",
            value=BATCH_EXAMPLE_TEXT,
            lines=18,
        )
        batch_btn = gr.Button("Hepsini Siniflandir", variant="primary")
        batch_out = gr.Dataframe(
            headers=["E-posta (kisa)", "Tahmin", "Guvenli (%)", "Phishing (%)", "Sure (ms)"],
            label="Sonuclar",
            wrap=True,
        )
        batch_btn.click(classify_batch, inputs=batch_in, outputs=batch_out)

    with gr.Tab("Model Bilgisi"):
        gr.Markdown(INFO_MD)


if __name__ == "__main__":
    demo.queue().launch(
        server_name=os.environ.get("GRADIO_SERVER_NAME", "127.0.0.1"),
        server_port=int(os.environ.get("GRADIO_SERVER_PORT", "7860")),
        inbrowser=True,
        show_error=True,
        css=CSS,
        theme=gr.themes.Soft(),
    )
