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
datasets:
- CohereLabs/aya_dataset
- merve/turkish_instructions
inference: false
---
# Örgü-1B Instruct v0.1 (deneysel)

[Örgü-1B Base v0.1](https://huggingface.co/aydinozturk/Orgu-1B-Base-v0.1) üzerine Türkçe talimatlarla ince ayar
yapılmış deneysel sohbet modelidir. Kısa sorulara akıcı Türkçe cevap verir; bilgi, hesap ve kod sorularında sık
hata yapar. Araç çağırma (tool calling) eğitimi almadı.

[Temel model](https://huggingface.co/aydinozturk/Orgu-1B-Base-v0.1) · [SFT kodu](https://github.com/aydinozturk/turkce-tokenizer/tree/main/lm/sft) · [Kullanım ve vLLM](https://github.com/aydinozturk/orgu-llm)

## Sohbet biçimi

Model eğitimde gördüğü JSON satırlı şablonu bekler; her parça ayrı tokenlaştırılır:

```
<BOS>{"system":"Sen yardımsever bir Türkçe asistansın.","tools":{}}
{"user":"Türk kahvesi nasıl yapılır?"}
assistant
{"text":"..."}<EOS>
```

`lm/sft/chat.py` OpenAI `messages` listesini bu şablona çevirir; `lm/sft/serve_chat.py` OpenAI uyumlu
`/v1/chat/completions` sunar (vLLM veya `ORGU_BACKEND=torch`). Örgü-88K v2 standart `AutoTokenizer` ile
çalışmaz; depodaki `orgu.py` ve `models/` gerekir.

```sh
ORGU_MODEL=Orgu-1B-Instruct ORGU_BACKEND=torch PYTHONPATH=.:lm/pretrain:lm/sft python lm/sft/serve_chat.py
```

## Eğitim

| | |
|---|---|
| Başlangıç | Örgü-1B Base v0.1 (1.082.083.328 parametre, 2.048 bağlam) |
| Veri | Aya veri kümesinin Türkçe satırları (3.809, insan yazımı) + `merve/turkish_instructions` satırlarının %30'u (14.503) |
| Genel metin | Her adımda hedef tokenların yarısı kadar BİLGEM ön eğitim metni |
| Token | 1,81 M talimat tokenı, 1 tur, 287 adım, 64 satır/adım |
| Optimizasyon | AdamW (0.9, 0.95), lr 1e-5, ısınma + kosinüs, ağırlık azaltma 0.1 |
| Kayıp | Yalnız asistan cevabı ve EOS |
| Donanım | 1× A100 80GB, ~8 dakika |

## Değerlendirme

| Ölçü | Base v0.1 | Instruct v0.1 |
|---|---:|---:|
| Talimat test kaybı (1.548 ayrık satır) | 3,161 | 2,588 |
| Genel Türkçe bit/bayt, 5 alan makro (düşük iyi) | 1,2953 | 1,2936 |
| Uzun mesafede kişi uyumu (çift) | 26/30 | 22/30 |

Örnek (sıcaklık 0,7, top-p 0,9, tohum 73):

> **Soru:** Şu metni tek cümleyle özetle: Şirketimiz bu yıl satışlarını yüzde yirmi artırdı, iki yeni şehirde şube açtı ve çalışan sayısını iki katına çıkardı.
> **Cevap:** Şirketimiz, satışlarında yüzde yirmi artış oldu ve iki yeni şehirde şube açtı. Çalışan sayımız iki katına çıktı.

Bilinen hatalar: "12 elma 4 kişiye" sorusuna 5 diyor; gezegenleri "A, B, C…" diye sayabiliyor; kendini
tanıtırken yer tutucu tekrarına düşebiliyor; kod örnekleri bozuk. 20 sorunun tamamı
[sonuç dosyasında](https://github.com/aydinozturk/turkce-tokenizer/blob/main/results/orgu-1b-instruct.json).

## Sınırlamalar ve lisans

Küçük ve deneysel bir modeldir; doğruluk gerektiren işlerde kullanmayın. Model ağırlıkları temel modelle aynı
MIT lisansıyla yayımlanır. Aya veri kümesi ve `merve/turkish_instructions` kartlarında Apache-2.0 olarak
işaretlidir; ikincisi Alpaca tarzı bir çeviridir ve kaynak verinin kullanım koşullarını devralabilir.
