# Örgü ve Bilge aynı parametre bütçesinde

[Bilge ile geliştirilmiştir](https://bilge.gov.tr/license) · [Sayısal sonuçlar](equal.json) · [Önceki kısa deney](MATCHED.md)

**Örgü-88K, Örgü-52K karşısındaki avantajını koruyamadı.** Testte %3,48 daha az token kullandı, fakat ortalama bit/bayt kaybı %2,06 daha yüksek çıktı (%95 aralık %1,89–2,24). Bilge tokenizerlı modele göre ise %0,31 daha az token ve %1,63 daha düşük kayıp elde etti (%95 aralık %1,49–1,77).

| Tokenizer | Test tokenı | Beş alan ortalaması ↓ | Tüm baytlar ↓ | Eğitim süresi |
|---|---:|---:|---:|---:|
| Örgü-52K | 187.948 | **1,8304** | **1,6796** | 14 dk 47 sn |
| Örgü-88K | **181.413** | 1,8682 | 1,7390 | 16 dk 21 sn |
| Bilge | 181.969 | 1,8992 | 1,7722 | 17 dk 25 sn |

Eğitim süreleri tek makinede eğitim döngüsüne ait. Veri hazırlığı ve test hariç. Aşağıda her hücre bit/bayt cinsinden kaybı gösteriyor.

| Tokenizer | Vikipedi | IMST | OPUS | BOUN | CNN |
|---|---:|---:|---:|---:|---:|
| Örgü-52K | **1,7044** | **2,0076** | **2,2061** | **1,8804** | **1,3536** |
| Örgü-88K | 1,7734 | 2,0207 | 2,2141 | 1,9011 | 1,4319 |
| Bilge | 1,8125 | 2,0597 | 2,2369 | 1,9298 | 1,4574 |

Örgü-52K beş alanda da en düşük kaybı verdi. Tüm test baytları birlikte sayıldığında her tokenı tahmin etmenin ortalama maliyeti Örgü-52K için 8,61 bit, Örgü-88K için 9,24 bit ve Bilge için 9,39 bit oldu. Örgü-88K'nın daha kısa dizileri, Örgü-52K'ya kıyasla token başına artan maliyeti karşılamadı.

Bu bütçede Türkçe metin tahmini için Örgü-52K'yı, aynı metni en az tokenla kodlama hedefi için Örgü-88K'yı tercih ederim. Bu ölçümler sohbet, muhakeme veya hazır Bilge-9B modelinin kalitesini değerlendirmiyor.

## Deney düzeni

**Amaç.** Önceki kısa deneyde Örgü-88K en düşük bit/bayt değerini vermişti. O deneyde modellerin parametre sayıları farklıydı. Burada aynı gövde ve toplam bütçe içinde her tokenizer için bir model eğittik. Bilge-9B-base yalnızca tokenizer sağladı. Üç dil modeli de sıfırdan eğitildi.

| Tokenizer | Tablodaki satır | Gömme genişliği | Son koordinatı sabit satır | Eğitimde metin tokenı |
|---|---:|---:|---:|---:|
| Örgü-52K | 52.003 | 176 | 37.656 | 44.362.412 |
| Örgü-88K | 88.000 | 104 | 192 | 42.595.425 |
| Bilge | 144.000 | 64 | 43.672 | 42.765.772 |

- [Beş Transformer bloğu](net.py) toplam 4.259.840 parametre içeriyor. Gizli boyut 256, dört dikkat başı, RoPE, RMSNorm ve SwiGLU kullanılıyor. Aynı tohumla üretilen beş bloğun başlangıç ağırlıkları tek tek karşılaştırıldı.
- Paylaşılan giriş ve çıkış tablosu, iki izdüşüm ve normalizasyon ölçeğine toplam 9.205.160 parametre ayrıldı. V satır ve e boyut için bu kısım (V + 513) × e parametre tutuyor. Tablonun son sütununda fazlalık kadar satırın son koordinatını sabit sıfır yaptık. Bu sıfırlar eğitilebilir ağırlıklar arasında sayılmıyor. Her modelde **13.465.000 eğitilebilir parametre** var.
- En büyük sözlüğe en dar gömme düştü. Bu karşılaştırma sabit bütçede tokenizer ve gömme boyutunun birlikte etkisini gösteriyor. Eğitim süresi veya hesaplama miktarı eşitlenmedi. Önceki deneyden farklı olarak eğitim miktarı, gömme genişlikleri, tohum ve öğrenme hızı takviminin uzunluğu birlikte değişti. Farkın tek nedenini bu tasarımla belirleyemeyiz.
- [Aynı 175.076 eğitim metnini](corpus.py) aynı sırayla bir kez kullandık. Toplam 237.614.787 UTF-8 baytı. Kimlik akışları kaynakla satır satır geri çözülerek denetlendi. Örgü-52K kendi sözlüğünü, Örgü-88K [genişletilmiş seçimi](../BILGE.md) kullandı. Tokenizerların sözlük oluşturma verileri farklı.
- Her kayıt BOS ve EOS ile ayrıldı. Kayıtlar arası dikkat açık. 10.917 AdamW güncellemesi, 16 × 256 konum, 200 ısınma adımı, tepe öğrenme hızı 0,003, kosinüs azalma ve gradyan normu sınırı 1. Sonraki token hedefleri adımlara olabildiğince eşit paylaştırıldı. Her hedef bir kez kullanıldı. Dolgu kayba katılmadı. Eğitimdeki metin tokenı sayıları kontrol kimliklerini içermiyor.
- [Önceki uzun deney](README.md) gibi tek başlangıç kullandık (73). Dış bellek yok. Daha önce de incelenmiş 4.897 ortak test kaydı var. Her kayıt kendi BOS işaretiyle başlıyor. Yalnızca metin tokenlarının negatif log₂ olasılıkları toplanıyor. Her alanda toplam bit, o alanın toplam UTF-8 baytına bölünüyor. Ana ölçüt beş alana eşit ağırlık veren ortalama. Tüm baytları birlikte sayan ölçüt uzun metinlere daha fazla ağırlık veriyor.
- %95 aralıkları alan içinde eşleştirilmiş kayıtları 5.000 kez yerine koyarak örnekledik. Bunlar test örneklemi belirsizliğini kapsıyor. Yeni başlangıçlar, veri seçimi ve model ayarı bu aralıklara dahil değil. Üçüncü taraf ön eğitim verileri ve benzer haber metinleriyle örtüşme dışlanamaz.

## Yeniden üretme

Proje kökünde Apple Silicon ve MLX ile [eğitim verisini ve ortak test dosyasını](README.md#yeniden-üretme) hazırlayın. [Bilge erişimi ve genişletilmiş seçim](../BILGE.md#çalıştırma) gerekiyor. Hazır tokenizer, eğitim ve değerlendirme verileri varsa ilk üç komut doğrudan kayıtların kodlanması ve kontrolüyle başlar.

```sh
.venv/bin/python lm/codec.py orgu88 bilge orgu52
.venv/bin/python lm/equal_report.py --audit
.venv/bin/python lm/equal.py orgu88 orgu52 bilge
.venv/bin/python lm/verify.py lm/runs/equal-*-73/
.venv/bin/python lm/equal_report.py
```

[Eğitim](equal.py) tamamlanmış ve girdi özeti eşleşen koşuların ağırlıklarını kullanarak testi tekrarlar. Yeni bir eğitim için ayrı bir kopyada çalışın. [Rapor betiği](equal_report.py) kayıtlardaki metin baytlarını, token sayılarını, parametre bütçesini ve eğitim akışı özetlerini doğrular. Yerel ağırlıklar ve kayıt düzeyindeki kayıplar lm/runs/equal-*-73 dizinlerindedir.

## Bağımsız Örgü-88K v2 ile ek deney

[Sayısal sonuçlar](equal-v2.json) · [Tokenizer eğitimi](../v2/README.md) · [9B için taslak](plan9b/README.md)

Aynı 175.076 kaydın kaynak özeti yeniden doğrulandı. Önceki üç modelin skorlarını koruduk, v2 için aynı 73 başlangıcıyla bir model daha eğittik. Örgü-88K v2, v1 ile aynı 104 boyutlu gömme tablosunu ve aynı gövdeyi kullanıyor. Yeni kimlikler nedeniyle tüm ağırlıklar sıfırdan eğitildi. Metinler 39.670.273 metin tokenına dönüştü. Toplam 40.020.424 eğitim hedefini 10.917 adımda tüketmek için adım başına 15 × 256 konum yeterli oldu. İlk üç model 16 × 256 kullandı. Her modelde 13.465.000 parametre var.

| Tokenizer | 4.897 test kaydında token | Alan ortalaması ↓ | Tüm baytlar ↓ |
|---|---:|---:|---:|
| Örgü-52K | 187.948 | **1,8304** | **1,6796** |
| Örgü-88K v1 | 181.413 | 1,8682 | 1,7390 |
| Örgü-88K v2 | **159.335** | 1,8872 | 1,7658 |
| Bilge | 181.969 | 1,8992 | 1,7722 |

Örgü-88K v2, Bilge tokenizerlı modelden %0,63 daha düşük ortalama kayıp verdi (%95 aralık %0,44–0,82). Vikipedi'de Bilge daha iyi, diğer dört alanda v2 önde. V2'nin kaybı v1'e göre %1,02, Örgü-52K'ya göre %3,10 daha yüksek. Bu tek başlangıçta token sayısındaki avantaj aynı oranda bit/bayt kazancına dönüşmedi. Sonuçlar 9B ölçeği için kanıt oluşturmaz. Gerçek Bilge-9B modeli kullanılmadı.

Önceki üç koşunun dosyaları, denetim çıktısı ve eğitim metinleri hazırsa aşağıdaki komutlarla v2 karşılaştırmasını tekrarlayabilirsiniz.

```sh
.venv/bin/python lm/encode_v2.py
.venv/bin/python lm/equal.py orgu88v2
.venv/bin/python lm/verify.py lm/runs/equal-orgu88v2-73
.venv/bin/python lm/equal_report.py --v2
```
