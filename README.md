# Örgü · Türkçe tokenizer ailesi

[![Colab’de Aç](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/aydinozturk/turkce-tokenizer/blob/main/colab_test.ipynb)

Örgü, Türkçe metinleri az sayıda tokenla ve lossless kodlamak için geliştirilmiş bir tokenizer ailesidir. Her ön parçayı mümkün olan en az sayıda tokena böler. Eşit uzunluktaki seçeneklerde Türkçe kök ve ek sınırlarını tercih eder.

Bu depoda tokenizerlar, eğitim kodları, Bilge karşılaştırmaları ve küçük dil modeli deneyleri bulunur. Örgü-88K v2 ile sıfırdan eğitilen 405M parametreli model ayrı yayımlanır: [GitHub · orgu-llm](https://github.com/aydinozturk/orgu-llm) · [Hugging Face · Orgu-405M-Base-v0.1](https://huggingface.co/aydinozturk/Orgu-405M-Base-v0.1)

## Hangi sürümü kullanmalıyım?

| Sürüm | Sözlük kaynağı | Ne zaman? | BPB ↓ |
|---|---|---|---:|
| **Örgü-88K v2** | [BİLGEM metinleriyle sıfırdan eğitildi](v2/README.md) | En az token | 1,8872 |
| **Örgü-52K** | Bu projede eğitildi | Küçük dil modelleri | **1,8304** |
| Örgü-88K v1 | [Bilge sözlüğünden seçildi](BILGE.md) | Önceki deneyleri yeniden üretmek | 1,8682 |
| Bilge (karşılaştırma) | TÜBİTAK BİLGEM | | 1,8992 |

BPB (bits per byte) sütunu, her tokenizerla eğitilen **13.465.000 parametreli** modelin beş test alanındaki ortalama loss değeridir. Düşük değer daha iyidir. Her model tek `seed` ile eğitildi, bu yüzden küçük farklar kesin sayılmamalıdır.

- Örgü-88K v2, önceki üç test alanında Bilge tokenizerına göre ortalama **%10,96 daha az token** üretti. Hazır sözlük depodadır. Bilge sözlüğü veya Hugging Face erişimi gerekmez.
- Örgü-52K, beş alanın tamamında en düşük loss değerini verdi. Daha az token üretmek tek başına daha düşük loss sağlamadı.
- Örgü-88K v1 [Bilge ile geliştirilmiştir](https://bilge.gov.tr/license).

## Tarayıcıda deneyin

**[orgu.aydinozturk.com](https://orgu.aydinozturk.com)** adresinde kurulum yapmadan Örgü-1B Instruct'a soru sorabilir, yazdığınız metnin Örgü-88K v2 ile nasıl tokenlara bölündüğünü görebilirsiniz.

[Colab defterini](https://colab.research.google.com/github/aydinozturk/turkce-tokenizer/blob/main/colab_test.ipynb) açıp **Çalışma zamanı → Tümünü çalıştır** seçeneğini kullanın. Defter, Örgü-52K'yı ve 11M parametreli dil modelini CPU üzerinde çalıştırır. Kendi metniniz için `metin` alanını değiştirip ilgili hücreyi yeniden çalıştırın.

## Raporlar

| Konu | Belge |
|---|---|
| Tokenizer araştırması | [TOKENIZER.md](TOKENIZER.md) |
| Örgü-88K v2 eğitimi | [v2/README.md](v2/README.md) |
| Bilge karşılaştırması | [BILGE.md](BILGE.md) |
| 175.076 metinde eşit parametreli karşılaştırma | [lm/EQUAL.md](lm/EQUAL.md) |
| 8.192 metinde üç `seed` ile deney | [lm/MATCHED.md](lm/MATCHED.md) |
| 11M dil modeli | [lm/README.md](lm/README.md) · [18 model](https://huggingface.co/aydinozturk/turkce-tokenizer) |
| BİLGEM ve üç Türkçe web kaynağıyla veri karışımı deneyi | [lm/blend/README.md](lm/blend/README.md) |
| Örgü-405M ve 1B–3B ön eğitim kodu | [lm/pretrain/README.md](lm/pretrain/README.md) |
| 2,23B toplam ve 1B aktif parametreli Örgü MoE prototipi | [lm/plan_moe/README.md](lm/plan_moe/README.md) |
| 9B mimari ve bütçe taslağı | [lm/plan9b/README.md](lm/plan9b/README.md) |
| Lisanslar ve atıflar | [NOTICE.md](NOTICE.md) |

**Aydın ÖZTÜRK**

## Hızlı başlangıç

Tokenizer için Python 3.12 yeterlidir. GitHub kopyasında ana model ağırlıkları da bulunur.

```bash
git clone https://github.com/aydinozturk/turkce-tokenizer.git
cd turkce-tokenizer
uv venv --python 3.12
source .venv/bin/activate
uv pip install -r requirements.txt
python orgu.py " öğrencilerimizden"
python -m unittest
```

```python
from orgu import Orgu52

tok = Orgu52()
ids = tok.encode(" öğrencilerimizden")
print(ids)                            # [4481, 18825]
print([tok.decode([i]) for i in ids]) # [' öğrenci', 'lerimizden']
assert tok.decode(ids) == " öğrencilerimizden"
```

### Örgü-88K v2

```python
from orgu import Orgu88V2
tok = Orgu88V2()
ids = tok.encode(" öğrencilerimizden")
assert ids == [4359, 51584]
assert tok.decode(ids) == " öğrencilerimizden"
```

Komut satırında `python orgu.py --size 88-v2 " öğrencilerimizden"` çalıştırın. V1 ve v2 aynı sayıda kimliğe sahip olsa da sözlükleri farklıdır. Her dil modeli kendi eğitildiği tokenizerla kullanılmalıdır.

### Örgü-88K v1

[Veri hazırlığı ve Bilge erişimi](BILGE.md#çalıştırma) ile genişletilmiş sözlük seçimini bir kez tamamlayın. Eğitim dosyaları ve C++17 derleyicisi gerekir. Seçim listesi zaten varsa doğrudan tokenizerı çalıştırabilirsiniz.

```bash
python prune_bilge.py --expanded
python orgu.py --size 88 " öğrencilerimizden"
```

```python
from orgu import Orgu88

tok = Orgu88()
ids = tok.encode(" öğrencilerimizden")
print(ids)  # [7155, 25160]
assert tok.decode(ids) == " öğrencilerimizden"
```

Önceki çalışmalardaki Ek-52K ve Ek-88K, sırasıyla Örgü-52K ve Örgü-88K olarak adlandırıldı. Eski kimlikler, model yolları ve `from ek import Ek` çağrısı korunuyor. İki sürümün token kimlikleri farklıdır.

### Örgü-52K ile 11M modeli çalıştırma

Apple Silicon üzerinde aynı sanal ortamda aşağıdaki komutları çalıştırın. Model özel MLX mimarisi kullanır.

```bash
uv pip install -r lm/requirements.txt
python lm/verify.py lm/runs/corpus-ek-73
python lm/score.py "Ankara'da" "Ankara'de"
python lm/generate.py lm/runs/corpus-ek-73 "Anadolu'da" --count 32
```

Bu temel model metin tamamlama ve olasılık ölçümü için eğitildi. Sohbet eğitimi görmedi. Yanlış bilgi, tekrarlanan ifadeler ve konu değişiklikleri üretebilir.

## Örgü-52K ile önceki 11M deneyinin bulguları

4.897 test kaydında her alanın BPB değerine eşit ağırlık verildi. Düşük değer daha iyi. Uzun eğitimde aynı metinler ve aynı mimari kullanıldı.

| Yöntem | Tek başına | Eğitim belleğiyle |
|---|---:|---:|
| Örgü-52K | 1,8140 | **1,6325** |
| Min (Türkçe tercihleri kapalı) | **1,8121** | 1,6344 |
| Standart BPE | 1,8293 | 1,6388 |

Örgü'nün loss değeri standart BPE'ye göre **%0,83** daha düşüktü. Min ile farkın confidence interval'ı sıfırı kapsıyordu. En büyük kazanım, model tahminlerini eğitimdeki benzer dizilerin devamlarıyla birleştirince geldi. Örgü'nün loss değeri **%10,01** düştü. Kişi uyumu testinde ise doğru sayısı 201'den 183'e geriledi.

Üç farklı `seed` ile yapılan kısa eğitimlerde Örgü, ortalama loss'ta BPE'yi %0,72 ve bonur'u %0,91 geçti. [Deneyler ve sınırlar](lm/README.md) · [Ham ölçümler](lm/corpus.csv) · [Üç tekrar](lm/repeats.json)

## Dağıtım

- GitHub'da kaynak kodu, Örgü-52K sözlükleri, ana model ve karşılaştırma sonuçları bulunur. Hugging Face kopyası diğer 17 modelin ağırlıklarını da içerir.
- Eğitim metinlerini geri oluşturabilen token akışı ve bellek dizini yayımlanmadı. Bellekli sonuçları yeniden üretmek için [eğitim yönergesini](lm/README.md#yeniden-üretme) izleyin.
- Özgün kod ve model ağırlıkları üzerindeki proje sahibine ait haklar [MIT](LICENSE) kapsamındadır. BOUN tabanlı lemma listesi ve üçüncü taraf kaynaklar için [atıflara ve koşullara](NOTICE.md) bakın.
