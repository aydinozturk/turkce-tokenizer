---
language:
- tr
license: mit
library_name: transformers
pipeline_tag: text-generation
base_model: aydinozturk/Orgu-1B-Base-v0.1
tags:
- llama
- turkish
- instruct
- sft
- chat
datasets:
- CohereLabs/aya_dataset
- merve/turkish_instructions
inference: false
---
# Örgü-1B Instruct v0.1 (deneysel)

[Örgü-1B Base v0.1](https://huggingface.co/aydinozturk/Orgu-1B-Base-v0.1) üzerine Türkçe instruction verisiyle SFT (supervised fine-tuning) yapılmış deneysel bir chat modelidir. Kısa sorulara akıcı Türkçe cevap verir; bilgi, hesap ve kod sorularında sık hata yapar. Tool calling eğitimi almadı. Eğitim single-turn konuşmalarla yapıldı; multi-turn sohbette ikinci cevaplar zayıf, soruyu tekrar edebiliyor.

[Temel model](https://huggingface.co/aydinozturk/Orgu-1B-Base-v0.1) · [SFT kodu](https://github.com/aydinozturk/turkce-tokenizer/tree/59000a5a8c8361f40d1cba861b19a717c1a2cf1c/lm/sft) · [Kullanım ve vLLM](https://github.com/aydinozturk/orgu-llm) · [Tokenizer araştırması](https://github.com/aydinozturk/turkce-tokenizer/tree/main/v2)

## Hızlı başlangıç

Bu depoyu indirip Python 3.12 ile CPU veya CUDA üzerinde çalıştırın. Örgü-88K v2 için depodaki `orgu.py` ve `models/` birlikte kullanılır. Standart `AutoTokenizer` bu özel tokenizer'ı ve chat template'i desteklemez. Python dosyalarını çalıştırmadan önce inceleyin.

```sh
hf download aydinozturk/Orgu-1B-Instruct-v0.1 --local-dir Orgu-1B-Instruct
cd Orgu-1B-Instruct
python -m pip install -r requirements.txt
python chat.py "Türk kahvesi nasıl yapılır?"
python chat.py            # interaktif sohbet
```

## Chat template

`chat.py` eğitimdeki chat template'i kurar. Her parça ayrı tokenize edilir; model cevabı JSON olarak yazıp EOS ile bitirir:

```
<BOS>{"system":"Sen yardımsever bir Türkçe asistansın.","tools":{}}
{"user":"Türk kahvesi nasıl yapılır?"}
assistant
{"text":"..."}<EOS>
```

OpenAI uyumlu `/v1/chat/completions` için [turkce-tokenizer deposundaki](https://github.com/aydinozturk/turkce-tokenizer/tree/59000a5a8c8361f40d1cba861b19a717c1a2cf1c/lm/sft) `serve_chat.py` kullanılabilir (`ORGU_BACKEND=torch` veya vLLM); LangChain `ChatOpenAI` ile bağlanır. Bu sunucu bu modelle vLLM backend'inde ayrıca test edilmedi.

## Eğitim

| Parameter | Value |
|---|---|
| Base model | Örgü-1B Base v0.1 (1,082,083,328 parameters, context 2048) |
| SFT data | Aya Dataset, Turkish rows (3,809, human-written) + 30% of `merve/turkish_instructions` train rows (14,503) |
| Pretraining text mix | BİLGEM pretraining shards, 0.5× the SFT target tokens per step |
| SFT tokens | 1.81M · 1 epoch · 287 steps · 64 examples per step |
| Optimizer | AdamW (0.9, 0.95) · weight decay 0.1 |
| Learning rate | 1e-5, warmup + cosine |
| Loss | assistant answer + EOS only (prompt masked) |
| Weights | BF16 · Safetensors · 2,164,187,616 bytes |

Adım adım train/validation loss [training.json](training.json), kaynaklar ve lisanslar [NOTICE.md](NOTICE.md) içindedir.

## Değerlendirme

| Metric | Base v0.1 | Instruct v0.1 |
|---|---:|---:|
| SFT test loss (1,548 held-out examples, düşük daha iyi) | 3.161 | 2.588 |
| Genel Türkçe `bits per byte` (BPB), 5 alan ortalaması (düşük daha iyi) | 1.2953 | 1.2936 |
| Uzun mesafede kişi uyumu (contrast pairs) | 26/30 | 22/30 |

İlk denemede çeviri verisinin tamamı ve 2 epoch kullanılınca genel Türkçe BPB 1.3906'ya kötüleşmişti. Bu sürüm çeviri payını azaltıp pretraining metni karıştırarak Base modelin düzeyini korur.

Örnek (`temperature=0.7`, `top_p=0.9`, `seed=73`):

> **Soru:** Şu metni tek cümleyle özetle: Şirketimiz bu yıl satışlarını yüzde yirmi artırdı, iki yeni şehirde şube açtı ve çalışan sayısını iki katına çıkardı.
>
> **Cevap:** Şirketimiz, satışlarında yüzde yirmi artış oldu ve iki yeni şehirde şube açtı. Çalışan sayımız iki katına çıktı.

Bilinen hatalar: "12 elma 4 kişiye" sorusuna 5 diyor; gezegenleri "A, B, C…" diye sayabiliyor; kendini tanıtırken placeholder tekrarına düşebiliyor; kod örnekleri bozuk. 20 sorunun tamamı [sonuç dosyasında](https://github.com/aydinozturk/turkce-tokenizer/blob/59000a5a8c8361f40d1cba861b19a717c1a2cf1c/results/orgu-1b-instruct.json).

## Sınırlamalar ve lisans

Küçük ve deneysel bir modeldir; doğruluk gerektiren işlerde kullanmayın. Context uzunluğu 2048 token. Model ağırlıkları ve özgün kod [MIT](LICENSE) ile yayımlanır. SFT verilerinin kartları Apache 2.0 belirtir; `merve/turkish_instructions` kökenini açıklamaz ve Alpaca tarzı bir çeviriye benzer. Ayrıntılar [NOTICE.md](NOTICE.md) içindedir.
