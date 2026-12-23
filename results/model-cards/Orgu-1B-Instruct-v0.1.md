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

[Örgü-1B Base v0.1](https://huggingface.co/aydinozturk/Orgu-1B-Base-v0.1) üzerine Türkçe talimatlarla ince ayar yapılmış deneysel sohbet modelidir. Kısa sorulara akıcı Türkçe cevap verir; bilgi, hesap ve kod sorularında sık hata yapar. Araç çağırma (tool calling) eğitimi almadı. Eğitim tek turlu sohbetlerle yapıldı; çok turlu sohbette ikinci cevaplar zayıf, soruyu tekrar edebiliyor.

[Temel model](https://huggingface.co/aydinozturk/Orgu-1B-Base-v0.1) · [SFT kodu](https://github.com/aydinozturk/turkce-tokenizer/tree/59000a5a8c8361f40d1cba861b19a717c1a2cf1c/lm/sft) · [Kullanım ve vLLM](https://github.com/aydinozturk/orgu-llm) · [Tokenizer araştırması](https://github.com/aydinozturk/turkce-tokenizer/tree/main/v2)

## Hızlı başlangıç

Bu depoyu indirip Python 3.12 ile CPU veya CUDA üzerinde çalıştırın. Örgü-88K v2 için depodaki `orgu.py` ve `models/` birlikte kullanılır. Standart `AutoTokenizer` bu özel bölümleme yöntemini ve sohbet şablonunu desteklemez. Python dosyalarını çalıştırmadan önce inceleyin.

```sh
hf download aydinozturk/Orgu-1B-Instruct-v0.1 --local-dir Orgu-1B-Instruct
cd Orgu-1B-Instruct
python -m pip install -r requirements.txt
python chat.py "Türk kahvesi nasıl yapılır?"
python chat.py            # etkileşimli sohbet
```

## Sohbet biçimi

`chat.py` eğitimdeki şablonu kurar. Her parça ayrı tokenlaştırılır, model cevabı JSON olarak yazıp EOS ile bitirir:

```
<BOS>{"system":"Sen yardımsever bir Türkçe asistansın.","tools":{}}
{"user":"Türk kahvesi nasıl yapılır?"}
assistant
{"text":"..."}<EOS>
```

OpenAI uyumlu `/v1/chat/completions` için [turkce-tokenizer deposundaki](https://github.com/aydinozturk/turkce-tokenizer/tree/59000a5a8c8361f40d1cba861b19a717c1a2cf1c/lm/sft) `serve_chat.py` kullanılabilir (`ORGU_BACKEND=torch` veya vLLM); LangChain `ChatOpenAI` ile bağlanır. Bu sunucu bu model üzerinde vLLM ile ayrıca test edilmedi.

## Eğitim

| | |
|---|---|
| Başlangıç | Örgü-1B Base v0.1 (1.082.083.328 parametre, 2.048 bağlam) |
| Veri | Aya veri kümesinin Türkçe satırları (3.809, insan yazımı) + `merve/turkish_instructions` eğitim satırlarının %30'u (14.503) |
| Genel metin | Her adımda hedef tokenların yarısı kadar ön eğitim metni (BİLGEM parçaları) |
| Token | 1,81 M talimat tokenı, 1 tur, 287 adım, 64 satır/adım |
| Optimizasyon | AdamW (0.9, 0.95), lr 1e-5, ısınma + kosinüs, ağırlık azaltma 0.1 |
| Kayıp | Yalnız asistan cevabı ve EOS |
| Donanım | 1× A100 80GB, ~8 dakika |
| Ağırlıklar | BF16 · Safetensors · 2.164.187.616 bayt |

Adım adım kayıplar [training.json](training.json), kaynaklar ve lisanslar [NOTICE.md](NOTICE.md) içindedir.

## Değerlendirme

| Ölçü | Base v0.1 | Instruct v0.1 |
|---|---:|---:|
| Talimat test kaybı (1.548 ayrık satır, düşük iyi) | 3,161 | 2,588 |
| Genel Türkçe bit/bayt, 5 alan makro (düşük iyi) | 1,2953 | 1,2936 |
| Uzun mesafede kişi uyumu (çift) | 26/30 | 22/30 |

İlk denemede çeviri verinin tamamı ve 2 tur kullanılınca genel Türkçe bit/bayt 1,3906'ya kötüleşmişti; bu sürüm çeviri payını azaltıp genel metin karıştırarak temel modelin düzeyini korur.

Örnek (sıcaklık 0,7, top-p 0,9, tohum 73):

> **Soru:** Şu metni tek cümleyle özetle: Şirketimiz bu yıl satışlarını yüzde yirmi artırdı, iki yeni şehirde şube açtı ve çalışan sayısını iki katına çıkardı.
>
> **Cevap:** Şirketimiz, satışlarında yüzde yirmi artış oldu ve iki yeni şehirde şube açtı. Çalışan sayımız iki katına çıktı.

Bilinen hatalar: "12 elma 4 kişiye" sorusuna 5 diyor; gezegenleri "A, B, C…" diye sayabiliyor; kendini tanıtırken yer tutucu tekrarına düşebiliyor; kod örnekleri bozuk. 20 sorunun tamamı [sonuç dosyasında](https://github.com/aydinozturk/turkce-tokenizer/blob/59000a5a8c8361f40d1cba861b19a717c1a2cf1c/results/orgu-1b-instruct.json).

## Sınırlamalar ve lisans

Küçük ve deneysel bir modeldir; doğruluk gerektiren işlerde kullanmayın. Bağlam 2.048 tokendır. Model ağırlıkları ve özgün kod [MIT](LICENSE) ile yayımlanır. İnce ayar verilerinin kartları Apache 2.0 belirtir; `merve/turkish_instructions` kökenini açıklamaz ve Alpaca tarzı bir çeviriye benzer. Ayrıntılar [NOTICE.md](NOTICE.md) içindedir.
