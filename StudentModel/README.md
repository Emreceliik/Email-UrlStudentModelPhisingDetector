# MobileBERT Phishing E-Posta Student Modeli

Bu klasor, `../TeacherModel/BERT-Phishing-Email-Model` altindaki fine-tuned
**BERT-base-uncased** ogretmen (teacher) modelinden, **MobileBERT** mimarisinde
bir ogrenci (student) modeli ureten **knowledge distillation** pipeline'ini ve
modeli test etmek icin Gradio tabanli bir arayuzu icerir.

## Klasor Yapisi

```
StudentModel/
- requirements.txt        # Bagimliliklar
- examples.py             # Ornek phishing / guvenli e-posta metinleri
- distill.py              # Knowledge distillation egitim scripti
- app.py                  # Gradio UI (mobilebert-phishing/ dizininden yukler)
- README.md               # Bu dosya
- mobilebert-phishing/    # distill.py calistirildiktan sonra olusur
```

## Kurulum

Python 3.10+ tavsiye edilir. Bu projede Python 3.13 ile dogrulandi.

```powershell
cd "C:\Users\Emre Celik\Desktop\Teach-StudentModel\StudentModel"
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

> Not: `transformers`, `MobileBertForSequenceClassification` icin
> `google/mobilebert-uncased` agirliklarini ilk calistirmada Hugging Face
> Hub'dan indirir. Dolayisiyla ilk distilasyon icin internet baglantisi gerekir.

## 1) Distilasyonu Calistirma

Varsayilan ayarlarla (3 epoch, batch 8, max_length 256, T=2.0, alpha=0.5):

```powershell
python distill.py
```

Hizli bir smoke test (kucuk bir alt kume ile, 1 epoch):

```powershell
python distill.py --epochs 1 --max_train_samples 2000 --max_eval_samples 500
```

Tamamlandiginda model `mobilebert-phishing/` altina kaydedilir. Bu dizin
`config.json`, `model.safetensors`, tokenizer dosyalari ve egitim
istatistiklerini iceren `distillation_meta.json` dosyasini barindirir.

### Onemli flag'ler

| Flag | Aciklama | Varsayilan |
| --- | --- | --- |
| `--epochs` | Egitim epoch sayisi | 3 |
| `--batch_size` | Egitim batch boyutu | 8 |
| `--max_length` | Token uzunluk siniri | 256 |
| `--temperature` | Distilasyon sicakligi T | 2.0 |
| `--alpha` | Hard CE kaybinin agirligi (0..1) | 0.5 |
| `--max_train_samples` | Egitim kumesini sinirlandir | None |
| `--student_init` | Baslangic MobileBERT checkpoint'i | `google/mobilebert-uncased` |
| `--output_dir` | Kayit dizini | `mobilebert-phishing` |

### Distilasyon Kaybi

Hinton et al. tarzi:

```
L_total = alpha * CE(student_logits, hard_label)
        + (1 - alpha) * T^2 * KL( softmax(student/T) || softmax(teacher/T) )
```

`alpha = 0` saf dark-knowledge transferi, `alpha = 1` standart fine-tuning'e
denk gelir. Varsayilan 0.5 ikisini esit agirlikla birlestirir.

### Sikistirma Orani

- Teacher (`bert-base-uncased`): ~110M parametre
- Student (`google/mobilebert-uncased`): ~25M parametre
- Yaklasik **~4.4x** parametre sikistirmasi.

## 2) Gradio Arayuzunu Calistirma

Distilasyon bittikten sonra:

```powershell
python app.py
```

Tarayicida `http://127.0.0.1:7860` adresinde acilir. Ozellikler:

- **Tek E-Posta** sekmesi: e-posta metnini girin, student modelin tahminini,
  guven skorunu ve token-bazli katki haritasini (occlusion attribution)
  gorun. "Teacher ile karsilastir" kutucugunu isaretlerseniz teacher BERT
  ayni metni isleyip yan kart olarak sonucunu da gosterir.
- **Toplu Test** sekmesi: birden fazla e-postayi `---` ile ayirip toplu
  siniflandirin. Tahmin, sinif olasiliklari ve sure tablo halinde gosterilir.
- **Model Bilgisi** sekmesi: mimari, etiketler ve aciklama yontemi hakkinda
  bilgi verir.

`SINGLE_EXAMPLES` (5 phishing + 5 guvenli) ornekleri arayuzde "Hazir test
ornekleri" altinda hazir tiklanabilir sekildedir.

## 3) Ornek Kullanim (Programatik)

```python
from pathlib import Path
import torch
from transformers import (
    MobileBertForSequenceClassification, MobileBertTokenizerFast,
)

model_dir = Path("mobilebert-phishing")
tok = MobileBertTokenizerFast.from_pretrained(model_dir)
model = MobileBertForSequenceClassification.from_pretrained(model_dir).eval()

text = (
    "URGENT: Your Apple ID has been used to sign in on a new device. "
    "Verify identity now at http://appleid-verify.security-check.xyz/login"
)
enc = tok(text, return_tensors="pt", truncation=True, max_length=256)
with torch.no_grad():
    probs = torch.softmax(model(**enc).logits, dim=-1)[0]
print({"Guvenli": probs[0].item(), "Phishing": probs[1].item()})
```

## Notlar

- Veri kumesi: [`zefang-liu/phishing-email-dataset`](https://huggingface.co/datasets/zefang-liu/phishing-email-dataset).
  Otomatik indirilir; train/test bolmesi yoksa script %10 test ile rastgele
  ayirir.
- Egitim CPU'da oldukca yavastir. Mumkunse GPU kullanin (CUDA otomatik
  algilanir). Dilerseniz `--device cpu` ile zorlayabilirsiniz.
- `app.py` calistirmadan once distilasyon tamamlanmis olmalidir; aksi halde
  uygulama `mobilebert-phishing/` dizini bulamadigi icin acik bir hata mesaji
  ile durur.
