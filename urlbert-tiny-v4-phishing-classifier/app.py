"""
URLBert Tiny v4 — Phishing Classifier Test Arayuzu
Yerel model dosyalarini kullanan, aciklayici (explainable) Gradio arayuzu.
"""

import os
import re
import time
from pathlib import Path
from urllib.parse import urlparse

import gradio as gr
import pandas as pd
import torch
from transformers import (
    BertForSequenceClassification,
    BertTokenizerFast,
)

MODEL_DIR = Path(__file__).parent.resolve()

LABEL_MAPPING = {"LABEL_0": "Guvenli", "LABEL_1": "Phishing"}
ID2NAME = {0: "Guvenli", 1: "Phishing"}

EXAMPLE_URLS = [
    ["huggingface.co/"],
    ["hu991ngface.com.ru/"],
    ["https://www.google.com/search?q=cursor+ai"],
    ["http://paypa1-secure-login.verify-account.tk/login"],
    ["https://github.com/openai/gpt-4"],
    ["http://apple-id-verify.support-team.ru/?session=abc123"],
    ["https://www.wikipedia.org/wiki/Phishing"],
    ["http://faceb00k-security-check.com/login.php"],
    ["https://stackoverflow.com/questions/tagged/python"],
    ["http://bank-of-america.account-update.xyz/secure"],
]

BATCH_EXAMPLES = """huggingface.co/
hu991ngface.com.ru/
https://www.google.com
http://paypa1-secure-login.verify-account.tk/login
https://github.com
http://apple-id-verify.support-team.ru/
https://twitter.com
http://faceb00k-security-check.com/login.php
https://www.youtube.com
http://amaz0n-prime-renewal.xyz/account/verify"""


SUSPICIOUS_TLDS = {
    "tk", "ml", "ga", "cf", "gq", "xyz", "top", "club", "click",
    "loan", "work", "country", "stream", "download", "bid", "win",
    "review", "racing", "party", "men", "trade", "kim", "pw",
}
SUSPICIOUS_KEYWORDS = [
    "login", "signin", "sign-in", "verify", "verification", "secure",
    "account", "update", "password", "banking", "confirm", "wallet",
    "support", "billing", "renewal", "suspended", "auth", "session",
    "recovery", "unlock",
]
KNOWN_BRANDS = [
    "paypal", "google", "apple", "microsoft", "facebook", "instagram",
    "amazon", "netflix", "github", "twitter", "youtube", "linkedin",
    "huggingface", "chase", "wellsfargo", "bankofamerica", "outlook",
    "office365", "dropbox", "yahoo", "gmail",
]


def load_classifier():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device_str = str(device).upper()
    print(f"[INFO] Used device: {device_str}")

    tokenizer = BertTokenizerFast.from_pretrained(str(MODEL_DIR))
    model = BertForSequenceClassification.from_pretrained(str(MODEL_DIR))
    model.to(device)
    model.eval()
    return tokenizer, model, device, device_str


TOKENIZER, MODEL, DEVICE, DEVICE_STR = load_classifier()


def predict_probs(text: str):
    enc = TOKENIZER(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=64,
    )
    enc = {k: v.to(DEVICE) for k, v in enc.items()}
    with torch.no_grad():
        logits = MODEL(**enc).logits
        probs = torch.softmax(logits, dim=-1)[0].cpu().tolist()
    return {"Guvenli": float(probs[0]), "Phishing": float(probs[1])}


def heuristic_flags(url: str):
    """Returns list of (text, kind) where kind in {'neg','pos','info'}."""
    flags = []
    raw = url.strip()
    parsed = urlparse(raw if "://" in raw else "http://" + raw)
    host = (parsed.hostname or "").lower()
    tld = host.rsplit(".", 1)[-1] if "." in host else ""
    full = raw.lower()

    if "://" in raw and parsed.scheme.lower() == "https":
        flags.append(("HTTPS sifrelemesi var", "pos"))
    elif "://" in raw and parsed.scheme.lower() == "http":
        flags.append(("HTTP kullaniyor (sifrelenmemis baglanti)", "neg"))

    if re.match(r"^\d{1,3}(\.\d{1,3}){3}$", host):
        flags.append(("Domain yerine ham IP adresi kullanilmis", "neg"))

    if "@" in raw:
        flags.append(("URL icinde '@' karakteri var (yonlendirme tuzagi)", "neg"))

    sub_count = host.count(".")
    if sub_count >= 3:
        flags.append((f"Cok fazla alt alan adi ({sub_count + 1} parca)", "neg"))

    if tld in SUSPICIOUS_TLDS:
        flags.append((f"Suphesi yuksek TLD: .{tld}", "neg"))

    hyphens = host.count("-")
    if hyphens >= 2:
        flags.append((f"Host adinda cok fazla tire ({hyphens})", "neg"))

    if len(raw) > 75:
        flags.append((f"URL uzunlugu yuksek ({len(raw)} karakter)", "neg"))

    if host.startswith("xn--") or ".xn--" in host:
        flags.append(("Punycode (xn--) iceren alan adi", "neg"))

    digit_map_a = str.maketrans({"0": "o", "1": "l", "3": "e", "4": "a", "5": "s", "7": "t", "8": "b", "9": "g"})
    digit_map_b = str.maketrans({"0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "7": "t", "8": "b", "9": "g"})
    host_variants = {host, host.translate(digit_map_a), host.translate(digit_map_b)}
    if any(ch.isdigit() for ch in host):
        for brand in KNOWN_BRANDS:
            if brand in host:
                continue
            if any(brand in v for v in host_variants):
                flags.append((f"Marka '{brand}' adina rakamla yapilmis taklit izi", "neg"))
                break

    keywords_found = sorted({k for k in SUSPICIOUS_KEYWORDS if k in full})
    if keywords_found:
        flags.append((f"Riskli anahtar kelimeler: {', '.join(keywords_found)}", "neg"))

    if not flags:
        flags.append(("Belirgin uyari kalibi tespit edilmedi", "pos"))

    return flags


def token_attribution(url: str):
    """Returns (segments, top_phish, top_safe).
    segments: list of (text, label) for gr.HighlightedText
    label in {'phishing','safe',None}
    top_phish/top_safe: list of (text, delta) for top contributors
    """
    enc = TOKENIZER(
        url,
        return_tensors="pt",
        return_offsets_mapping=True,
        truncation=True,
        max_length=64,
    )
    input_ids = enc["input_ids"].to(DEVICE)
    attention_mask = enc["attention_mask"].to(DEVICE)
    offsets = enc["offset_mapping"][0].tolist()
    n = input_ids.shape[1]

    with torch.no_grad():
        base_probs = torch.softmax(
            MODEL(input_ids=input_ids, attention_mask=attention_mask).logits,
            dim=-1,
        )[0]
        base_phish = float(base_probs[1].item())

    mask_id = TOKENIZER.mask_token_id
    batch_ids = input_ids.repeat(n, 1).clone()
    for i in range(n):
        batch_ids[i, i] = mask_id
    batch_mask = attention_mask.repeat(n, 1)

    with torch.no_grad():
        out_probs = torch.softmax(
            MODEL(input_ids=batch_ids, attention_mask=batch_mask).logits,
            dim=-1,
        )
        phish_per_mask = out_probs[:, 1].cpu().tolist()

    raw_tokens = []
    last_end = 0
    for i, (start, end) in enumerate(offsets):
        if start == 0 and end == 0:
            continue
        gap = url[last_end:start] if start > last_end else ""
        text = url[start:end]
        delta = base_phish - phish_per_mask[i]
        raw_tokens.append({"gap": gap, "text": text, "delta": delta})
        last_end = end
    trailing = url[last_end:] if last_end < len(url) else ""

    deltas = [t["delta"] for t in raw_tokens]
    max_abs = max((abs(d) for d in deltas), default=0.0)
    floor = max(max_abs * 0.15, 1e-5)

    segments = []
    for tok in raw_tokens:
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
        [(t["text"], t["delta"]) for t in raw_tokens if t["delta"] > 0],
        key=lambda x: x[1],
        reverse=True,
    )
    sorted_neg = sorted(
        [(t["text"], t["delta"]) for t in raw_tokens if t["delta"] < 0],
        key=lambda x: x[1],
    )
    top_phish = sorted_pos[:4]
    top_safe = sorted_neg[:4]

    return segments, top_phish, top_safe


def build_explanation_md(url: str, probs, top_phish, top_safe, flags):
    pred_id = 1 if probs["Phishing"] >= probs["Guvenli"] else 0
    pred_name = ID2NAME[pred_id]
    pred_score = probs["Phishing"] if pred_id == 1 else probs["Guvenli"]

    lines = []
    lines.append(f"### Karar: **{pred_name}**  ({pred_score:.2%})")
    lines.append("")
    def fmt(d: float) -> str:
        if abs(d) >= 0.001:
            return f"{d:+.4f}"
        return f"{d:+.2e}"

    lines.append("**Modeli phishing tarafa iten parcalar**")
    if top_phish:
        for t, d in top_phish:
            lines.append(f"- `{t}` &nbsp; (etki {fmt(d)})")
    else:
        lines.append("- Belirgin bir parca yok.")

    lines.append("")
    lines.append("**Modeli guvenli tarafa iten parcalar**")
    if top_safe:
        for t, d in top_safe:
            lines.append(f"- `{t}` &nbsp; (etki {fmt(d)})")
    else:
        lines.append("- Belirgin bir parca yok.")

    lines.append("")
    lines.append("**URL ozellikleri (kural tabanli)**")
    for text, kind in flags:
        prefix = "Risk:" if kind == "neg" else "Iyi:" if kind == "pos" else "Bilgi:"
        lines.append(f"- **{prefix}** {text}")

    lines.append("")
    lines.append(
        "_Not: Etki degerleri occlusion yontemiyle hesaplandi: ilgili token "
        "[MASK] ile degistirildiginde phishing olasiliginin ne kadar dustugunu_ "
        "_ya da arttigini gosterir._"
    )

    return "\n".join(lines)


def classify_single(url: str):
    empty_segments = []
    if not url or not url.strip():
        warn_card = "<div style='padding:14px;color:#a50e0e;'>Lutfen bir URL girin.</div>"
        return warn_card, {}, "", empty_segments, ""

    url = url.strip()
    t0 = time.perf_counter()
    probs = predict_probs(url)
    elapsed_ms = (time.perf_counter() - t0) * 1000

    pred_id = 1 if probs["Phishing"] >= probs["Guvenli"] else 0
    pred_name = ID2NAME[pred_id]
    top_score = probs["Phishing"] if pred_id == 1 else probs["Guvenli"]

    is_phish = pred_id == 1
    bg = "#fdecea" if is_phish else "#e8f0fe"
    border = "#c5221f" if is_phish else "#1a73e8"
    txt = "#a50e0e" if is_phish else "#174ea6"

    card = f"""
    <div style="padding:18px;border-radius:10px;background:{bg};
                border-left:4px solid {border};
                font-family:-apple-system,Segoe UI,Roboto,sans-serif;">
        <div style="font-size:12px;color:#5f6368;letter-spacing:.04em;
                    text-transform:uppercase;margin-bottom:6px;">Tahmin</div>
        <div style="font-size:22px;font-weight:600;color:{txt};">{pred_name}</div>
        <div style="margin-top:12px;font-size:13px;color:#3c4043;">
            Guven skoru: <b>{top_score:.4f}</b> &nbsp;|&nbsp;
            Sure: <b>{elapsed_ms:.1f} ms</b> &nbsp;|&nbsp;
            Cihaz: <b>{DEVICE_STR}</b>
        </div>
        <div style="margin-top:6px;font-size:13px;color:#5f6368;word-break:break-all;">
            URL: <code>{url}</code>
        </div>
    </div>
    """
    summary = f"{pred_name} ({top_score:.4f}) | {elapsed_ms:.1f} ms"

    segments, top_phish, top_safe = token_attribution(url)
    flags = heuristic_flags(url)
    explanation_md = build_explanation_md(url, probs, top_phish, top_safe, flags)

    return card, probs, summary, segments, explanation_md


def classify_batch(text: str):
    cols = ["URL", "Tahmin", "Guvenli (%)", "Phishing (%)", "Sure (ms)"]
    if not text or not text.strip():
        return pd.DataFrame(columns=cols)

    urls = [u.strip() for u in text.splitlines() if u.strip()]
    rows = []
    for url in urls:
        t0 = time.perf_counter()
        probs = predict_probs(url)
        elapsed_ms = (time.perf_counter() - t0) * 1000
        good = probs["Guvenli"]
        fish = probs["Phishing"]
        pred = "Phishing" if fish >= good else "Guvenli"
        rows.append(
            {
                "URL": url,
                "Tahmin": pred,
                "Guvenli (%)": round(good * 100, 2),
                "Phishing (%)": round(fish * 100, 2),
                "Sure (ms)": round(elapsed_ms, 1),
            }
        )

    return pd.DataFrame(rows, columns=cols)


CSS = """
.gradio-container { max-width: 1100px !important; margin: 0 auto; }
#title h1 { margin-bottom: 4px; }
footer { visibility: hidden; }
"""


with gr.Blocks(title="URLBert v4 Phishing Classifier") as demo:
    gr.Markdown(
        f"""
# URLBert Tiny v4 — Phishing Classifier
Student model test arayuzu. Yerel model dizininden yuklendi. Cihaz: **{DEVICE_STR}**.
        """,
        elem_id="title",
    )

    with gr.Tab("Tek URL Testi"):
        with gr.Row():
            with gr.Column(scale=2):
                url_in = gr.Textbox(
                    label="URL",
                    placeholder="orn. https://huggingface.co/",
                    lines=1,
                )
                with gr.Row():
                    run_btn = gr.Button("Siniflandir", variant="primary")
                    clear_btn = gr.Button("Temizle")
                summary_box = gr.Textbox(label="Ozet", interactive=False)
                score_label = gr.Label(num_top_classes=2, label="Sinif olasiliklari")

            with gr.Column(scale=3):
                result_html = gr.HTML(label="Sonuc")
                tokens_view = gr.HighlightedText(
                    label="Token bazli katki (kirmizi: phishing, yesil: guvenli)",
                    combine_adjacent=True,
                    show_legend=True,
                    color_map={"phishing": "#fdecea", "guvenli": "#e6f4ea"},
                )
                explanation_md = gr.Markdown(label="Aciklama")

        gr.Examples(
            examples=EXAMPLE_URLS,
            inputs=[url_in],
            label="Hazir test ornekleri",
            examples_per_page=10,
        )

        outputs = [result_html, score_label, summary_box, tokens_view, explanation_md]
        run_btn.click(classify_single, inputs=url_in, outputs=outputs)
        url_in.submit(classify_single, inputs=url_in, outputs=outputs)
        clear_btn.click(
            lambda: ("", "", {}, "", [], ""),
            outputs=[url_in, result_html, score_label, summary_box, tokens_view, explanation_md],
        )

    with gr.Tab("Toplu Test"):
        gr.Markdown("Her satira bir URL yazin. Tum URL'leri tek seferde siniflandirir.")
        batch_in = gr.Textbox(
            label="URL listesi (her satir bir URL)",
            value=BATCH_EXAMPLES,
            lines=12,
        )
        batch_btn = gr.Button("Hepsini Siniflandir", variant="primary")
        batch_out = gr.Dataframe(
            headers=["URL", "Tahmin", "Guvenli (%)", "Phishing (%)", "Sure (ms)"],
            label="Sonuclar",
            wrap=True,
        )
        batch_btn.click(classify_batch, inputs=batch_in, outputs=batch_out)

    with gr.Tab("Model Bilgisi"):
        gr.Markdown(
            """
### CrabInHoney/urlbert-tiny-v4-phishing-classifier
- **Parametre:** ~3.69M (BERT-tiny varyanti)
- **Etiketler:** `LABEL_0 -> Guvenli`, `LABEL_1 -> Phishing`
- **Egitim verisi:** [ealvaradob/phishing-dataset](https://huggingface.co/datasets/ealvaradob/phishing-dataset) (`urls.json`)
- **Metrikler (v4):** Accuracy 0.9907 | Precision 0.9945 | Recall 0.9855 | F1 0.9900
- **Yukleme:** Bu arayuz modeli yerel dizinden yukler.

#### Aciklama nasil uretiliyor?
1. **Token bazli occlusion attribution:** URL tokenize edilir; her token tek tek `[MASK]` ile degistirilip yeniden skor hesaplanir. Phishing olasiligindaki dusus o tokenin phishing'e olan katkisidir.
2. **Heuristik kontroller:** HTTPS varligi, IP literali, supheli TLD'ler, marka taklidi (paypa1, faceb00k vb.), riskli anahtar kelimeler ve URL uzunlugu gibi kural tabanli ozellikler kontrol edilir.
            """
        )


if __name__ == "__main__":
    demo.queue().launch(
        server_name=os.environ.get("GRADIO_SERVER_NAME", "127.0.0.1"),
        server_port=int(os.environ.get("GRADIO_SERVER_PORT", "7860")),
        inbrowser=True,
        show_error=True,
        css=CSS,
        theme=gr.themes.Soft(),
    )
