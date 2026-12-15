# Aynı metinde Örgü-52K, Örgü-88K ve Bilge

[Bilge ile geliştirilmiştir](https://bilge.gov.tr/license) · [Sözlük seçimi](../BILGE.md) · [Deney sonuçları](matched.json)

**Örgü-88K, üç başlangıcın her birinde en düşük ortalama bit/bayt değerini verdi.** Örgü-52K'ya göre %3,48 daha az test tokenı ve %0,82 daha düşük kayıp elde etti. Bilge tokenizerı da Örgü-52K'ya göre %3,18 daha az token üretti, ancak kayıp %0,99 arttı. Token sayısı tek başına model sıralamasını açıklamıyor.

| Tokenizer | Parametre | Test tokenı | Alan ortalaması | Tüm baytlar | Ortalama eğitim süresi |
|---|---:|---:|---:|---:|---:|
| Örgü-52K | 10.985.600 | 187.948 | 2,2764 | 2,2207 | 33,5 sn |
| Örgü-88K | 15.589.504 | 181.413 | **2,2577** | **2,2097** | 44,6 sn |
| Bilge | 22.757.504 | 181.969 | 2,2990 | 2,2467 | 62,6 sn |

Eğitim süreleri bu makinedeki eğitim döngüsü içindir. Veri hazırlama ve test dahil değil. Örgü-88K, Örgü-52K'ya göre yaklaşık %42 daha fazla parametre kullandı. Eğitim süresi yaklaşık %33 arttı.

| Tokenizer | Vikipedi | IMST | OPUS | BOUN | CNN |
|---|---:|---:|---:|---:|---:|
| Örgü-52K | 2,3418 | 2,3496 | 2,5835 | 2,2452 | **1,8620** |
| Örgü-88K | **2,3291** | **2,3278** | **2,5444** | **2,2179** | 1,8695 |
| Bilge | 2,3707 | 2,3747 | 2,5975 | 2,2635 | 1,8888 |

| Başlangıç | Örgü-52K | Örgü-88K | Bilge |
|---|---:|---:|---:|
| 42 | 2,2709 | 2,2576 | 2,2980 |
| 137 | 2,2630 | 2,2574 | 2,2841 |
| 911 | 2,2955 | 2,2582 | 2,3150 |

Örgü-88K'nın ortalama kayıp avantajı Örgü-52K'ya karşı %0,82 (%95 aralık %0,70–0,95), Bilge'ye karşı %1,80 (%1,71–1,89). Örgü-52K'ya göre kazanç tek tek başlangıçlarda %0,25 ile %1,62 arasında değişti. Haberlerde her üç başlangıçta da Örgü-52K daha iyi çıktı.

**Daha az token neden her zaman yetmiyor?** Tüm testte bit/bayt, token/bayt ile bit/token çarpımına eşit. Örgü-52K için ortalama 11,39 bit/token, Örgü-88K için 11,74 ve Bilge için 11,90 ölçtük. Örgü-88K'da uzunluğun azalması token başına maliyet artışını karşıladı. Bilge'de karşılamadı. [Eğitimde hiç geçmeyen test tokenlarının payı](matched_coverage.json) sırasıyla %0,20, %1,02 ve %1,47. Bu gözlem, az veriyle büyük sözlük öğrenmenin güçlüğüyle uyumlu. Tek başına nedensellik göstermiyor.

Bu kısa eğitimde ortalama kayıp için Örgü-88K, daha küçük model ve haber alanı için Örgü-52K öne çıktı. Sonuçlar daha uzun eğitime, eşit parametre bütçesine veya Bilge-9B'nin kendi kalitesine genellenemez.

## Deney düzeni

Üç küçük GPT'yi sıfırdan eğittik. Bilge sütununda yalnızca Bilge-9B-base'in 144.000 kimlikli tokenizerı kullanıldı. 9B modelinin ağırlıkları kullanılmadı. Örgü-88K, genişletilmiş seçim verisiyle oluşturulan sözlük ve Örgü bölme algoritmasını kullanıyor. Örgü-52K önceki çalışmanın tokenizerı. Üçünde de dış bellek kapalı.

- [Aynı eğitim akışının](corpus.py) ilk 8.192 kaydı, 11.034.851 UTF-8 baytı, tek geçiş. Ham kayıtların sırası ve SHA-256 özeti aynı. Sözlük seçimi için daha geniş veri kullanılmıştı.
- Her tokenizer için 42, 137 ve 911 başlangıçları. Her başlangıçta gömme tablosu dışındaki ilk ağırlıkların birebir eşleştiğini kontrol ettik. Aynı beş blok, 256 gizli boyut, dört baş, RoPE, RMSNorm, SwiGLU, 128 boyutlu paylaşılan giriş ve çıkış tablosu.
- 512 AdamW güncellemesi, 0,003 tepe öğrenme hızı, 42 adım ısınma, kosinüs azalma ve 256 token bağlam. Belgeler BOS ve EOS ile ayrıldı. Akış 512 eşit veya bir hedef farklı dilime bölündü. Her adımda 16 dizinin sonunda kalan dolgu hedefleri kayıptan çıkarıldı. Bu sayede her koşu aynı ham metnin tamamını gördü. Adım sınırları ve bağlamın kapsadığı bayt sayısı değişebilir.
- Sözlük büyüklüğüyle parametre ve işlem maliyeti de değişiyor. Örgü-52K için önceki mimarinin 52.032 satırı korundu. Örgü-88K ve Bilge için sırasıyla 88.000 ve 144.000 satır kullanıldı. Dolayısıyla sonuç tokenizer ile sözlük boyutunun birlikte etkisini ölçüyor.
- [Ortak değerlendirme](evaluate.py) önceki çalışmadaki 4.897 kaydı kullanıyor. Her kayıt BOS ile başlıyor. Sadece metin tokenlarının negatif log olasılıkları bit cinsinden toplanıp alanın UTF-8 bayt sayısına bölünüyor. Ana ölçüt beş alanın eşit ağırlıklı ortalaması. Tüm baytları birlikte değerlendiren sonuç ayrıca raporlanıyor. Düşük değer daha iyi.
- Alan içinde aynı kayıtları modeller arasında eşleştirerek 5.000 kez yeniden örnekledik. %95 aralıkları üç başlangıcın ortalama kayıt kayıpları üzerinden hesapladık. Bu aralıklar başlangıç ve eğitim verisi değişkenliğini kapsamıyor. Alanlar önceki tokenizer deneylerinde de kullanıldı. Haber kaynakları ile dış tokenizer eğitim verilerinde örtüşme olabilir.

## Yeniden üretme

Apple Silicon ve MLX ile proje kökünden çalıştırın. [Önceki deneydeki](README.md) kaynak dosyalarına, Örgü sözlüğüne ve Bilge tokenizer erişimine ihtiyaç var. Mevcut lm/cache/train.jsonl, lm/cache/common.json ve data/bilge/ek88000_expanded.json dosyaları hazırsa hazırlık adımlarını atlayın.

```sh
uv pip install -r lm/requirements.txt
mkdir -p lm/cache lm/runs
.venv/bin/python lm/corpus.py
.venv/bin/python lm/evaluate.py --prepare
.venv/bin/python prune_bilge.py --expanded
```

```sh
.venv/bin/python lm/matched.py
.venv/bin/python lm/matched_report.py
.venv/bin/python lm/matched_coverage.py
.venv/bin/python lm/verify.py lm/runs/matched8192-*/
```

[Koşu betiği](matched.py) bitmiş koşuları tekrar kullanır. Yeni eğitim için TAG değerini değiştirin. Ağırlıklar ve kayıt düzeyindeki skorlar lm/runs/matched8192-* içinde yerel tutulur. Bu deneyde sözlükleri veya ağırlıkları dışarıya yayımlamadık.
