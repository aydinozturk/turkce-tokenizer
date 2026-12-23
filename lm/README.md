# Örgü-52K ile Türkçe dil modeli

MLX ile sıfırdan eğitilmiş, 10.985.600 parametreli bir sonraki token tahmin modeli. Türkçe metinlerin olasılığını ölçebilir ve metin sürdürebilir. Sohbet veya talimat eğitimi yapılmadı. Serbest üretimde yanlış bilgi, tekrar ve konu kayması sık görülüyor. Özellikle bellek açıkken eğitimden cümleler aktarabilir.

**Önerilen kullanım** — benzer iki Türkçe ifadenin model tarafından ne kadar beklenir bulunduğunu karşılaştırmak. Örneğin model bellekle “Ankara'da” için 12,58 bit, “Ankara'de” için 17,95 bit hesapladı. Daha düşük maliyet, modelin daha olası bulduğu diziyi gösterir. Bu skor bir dilbilgisi kuralının doğruluk olasılığı değildir.

[Tam veriyle eşit parametre karşılaştırması](EQUAL.md) · [Örgü-52K, Örgü-88K ve Bilge tokenizerlarının aynı metinle karşılaştırması](MATCHED.md) · [Bilge ile geliştirilmiştir](https://bilge.gov.tr/license)

## Çalıştırma

Önce [kurulumu](../README.md) tamamlayın. Komutları depo kökünde çalıştırın. `--memory` için aşağıdaki bellek hazırlığı gerekir. Belleksiz kullanımda yalnızca model, tokenizer ve Python bağımlılıkları gerekir.

```bash
source .venv/bin/activate
python lm/score.py --memory "Ankara'da" "Ankara'de"
python lm/score.py "Biz dün okula gittik." "Biz dün okula gittim."
python lm/generate.py lm/runs/corpus-ek-73 "Anadolu'da" --count 40 --seed 42
python lm/generate.py lm/runs/corpus-ek-73 "Anadolu'da" --count 40 --memory
```

[Ağırlıklar](runs/corpus-ek-73/model.safetensors) yaklaşık 44 MB. [Yapılandırma](runs/corpus-ek-73/config.json) ve [eğitim kaydı](runs/corpus-ek-73/log.jsonl) aynı klasörde. Örgü-52K, [ana sözlük](../models/bpe.json), [lemma listesi](../models/lemmas.json) ve [Örgü kodu](../orgu.py) ile çalışır. Kontrol kimlikleri 52000, 52001 ve 52002. Bellek seçeneği için eğitim akışı ve derlenmiş dizin kodu gerekir. Yaklaşık 89 MB token akışı ve 179 MB sıralı dizin ek yük getirir. Bu dosyalar eğitim metinlerini yeniden oluşturabildiği için yerel tutulmalıdır.

### İsteğe bağlı bellek hazırlığı

Aşağıdaki adımlar üçüncü taraf verilerini indirir ve ana model için yerel token akışını hazırlar. Kodun eğitimde kullanılan sırayla eşleşmesi önemlidir. Ham veriler için [kullanım koşullarını](../NOTICE.md) inceleyin.

```bash
bash fetch.sh
mkdir -p lm/cache
clang++ -O3 -std=c++17 -dynamiclib lm/ngram.cpp -o lm/cache/ngram.dylib
python lm/corpus.py
python lm/codec.py ek
grep '  lm/cache/ek.bin$' lm/checksums.txt | shasum -a 256 -c -
```

## Uzun eğitim

Üç model aynı karıştırılmış 175.076 metnin neredeyse tamamını bir kez gördü. Örgü ve Min 44.711.936, BPE 44.990.464 target token gördü. Akışın sonundaki eksik grup atıldı. `seed` 73. Ön denemelerdeki ağırlıklar kullanılmadı.

| Model | Vikipedi | IMST | OPUS | BOUN | Haber | Ortalama ↓ | Ek seçimi ↑ | Kişi uyumu ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Örgü + bellek | 1,400 | 1,844 | 1,999 | 1,730 | 1,190 | **1,6325** | **1312** | 183 |
| Min + bellek | 1,400 | 1,846 | 2,007 | 1,734 | 1,184 | 1,6344 | 1300 | 144 |
| BPE + bellek | 1,401 | 1,853 | 2,017 | 1,736 | 1,187 | 1,6388 | 1302 | 171 |
| Min | 1,713 | 1,972 | 2,144 | 1,862 | 1,370 | 1,8121 | 1227 | 155 |
| Örgü | 1,720 | 1,968 | 2,138 | 1,862 | 1,381 | 1,8140 | 1257 | 201 |
| BPE | 1,732 | 1,986 | 2,170 | 1,875 | 1,385 | 1,8293 | 1225 | **205** |

İlk altı sayısal sütun BPB (bits per byte). Min, aynı sözlükte minimum token sayısını koruyup Türkçe kök ve ek tercihlerini kapatır. Standart BPE aynı sözlüğün normal birleştirme sırasını kullanır. Örgü'nün BPE'ye göre loss değeri %0,834 daha düşük. %95 eşleştirilmiş bootstrap aralığı %0,698 ile %0,977. Min ile Örgü arasındaki farkta aralık sıfırı içeriyor. Bu nedenle Türkçe kuralların tek başına loss'u düşürdüğü sonucu çıkmıyor.

**En büyük kazanım** eğitim verisindeki son 1–8 tokenlık eşleşmelerin devamlarını sinir ağının tahminleriyle karıştırınca geldi. Örgü modelinde loss %10,01 azaldı (%95 confidence interval %9,75–10,28). Aynı bellek BPE'ye de uygulanınca Örgü'nün avantajı %0,385. Tek token sıklığına dayanan kontrol 2,446, onun üzerine aynı türde bellek eklenen sinir ağsız kontrol 1,811 BPB verdi. Bu kontroller için [ölçümler](runs/corpus-ek-73/control.json) mevcut.

Testte eğitimle aynı dokuz ardışık Örgü tokenını paylaşan kayıtları da çıkarınca 4.207 kayıt kaldı. Örgü 1,8425, Örgü + bellek 1,6970 BPB verdi. Bu alt kümede kazanım %7,89. Bu kontrol daha kısa eşleşmeleri ve anlamca yakın kopyaları elemez. [Sonuçlar](novel.log)

### İki Türkçe davranış testi

- [Ek seçimi](suffix.py) 1.392 farklı sözcük veya sayı ve ek birleşiminde kaynakta görülen eki, ünlüsü değiştirilmiş seçenekle karşılaştırır. Örneğin “Ankara'da” ve “Ankara'de”. En fazla 64 karakter sol context kullanılır. Kaynak yazımında hata olabilir. Karşılaştırma tek bir ekin alternatifleriyle sınırlıdır. Örgü'nün başarısı %90,3'ten %94,3'e çıktı.
- [Kişi uyumu](agreement.py) 32 yüklem, dört zaman ifadesi ve iki zamir çiftiyle 256 çapraz karşılaştırma yapar. “Ben gittim” ve “Biz gittik” çiftinin toplam maliyeti, yüklemler yer değiştirdiğindeki maliyetle karşılaştırılır. Bellek açıkken Örgü 201'den 183 doğruya düştü. Şablonlar birbirine bağlıdır. Bunlar keşif amaçlı sonuçlardır.

## Eğitim ve ölçüm ayrıntıları

Beş causal Transformer block, hidden size 256, dört attention head, RoPE, RMSNorm, SwiGLU ve paylaşılan (tied) 128 boyutlu input/output embedding kullanıldı. Tüm modellerde hesap yükünü eşitlemek için 52.032 çıkış satırı var. Daha küçük sözlükler kalan satırları hedef olarak kullanmıyor. Bu yaklaşım küçük sözlüğün gerçek donanım hız avantajını ölçmez. Context 256 token, batch 16 dizi, step başına 4.096 target token, AdamW, peak learning rate 0.003, linear warmup ve cosine decay kullanıldı. Ağırlıklar FP32, ana matris çarpımları BF16. Belgeler BOS ve EOS ile ayrılıp birleştirildi. Blok içinde belgeler arası attention açık. Değerlendirmede her kayıt ayrı başlıyor.

Model, her metnin sabit tokenizer ile kodlanmış dizisine olasılık atar. BOS ilk tokenın tahmininde context'tir. EOS, BOS ve padding skora eklenmez. Kayıt içindeki negatif logaritmik olasılıklar 2 tabanında toplanır. Her kümenin toplam bit sayısı özgün UTF-8 bayt sayısına bölünür. Beş alanın her biri son ortalamaya eşit ağırlık verir. Token başına perplexity, farklı sözlüklerde aynı birimi ifade etmediği için sıralamada kullanılmadı.

[Korpus hazırlığı](corpus.py) eğitim metinlerini 3.000 karakterle, değerlendirme kayıtlarını ilk 384 karakterle sınırlar. 24 karakterden kısa, tekrarlı veya eğitim verisinde aynen bulunan test parçaları çıkarılır. [Ortak filtre](evaluate.py) lossless geri çevrilebilen ve context'e sığan kayıtları seçer. 309 Vikipedi validation kaydı ayrıldı. Testte 1.182 Vikipedi, 814 IMST, 1.403 OPUS, 862 BOUN ve 636 haber kaydı var. Aynı değerlendirme kaynakları önceki tokenizer çalışmasında da incelendi. Haber kaynakları ve üçüncü taraf tokenizer eğitim verileri örtüşebilir. [Veri kaynakları ve kullanım notları](../TOKENIZER.md) önceki raporda.

[Bellek](memory.py) yalnızca ilgili modelin gördüğü eğitim akışını kullanır. Her konumda kısa context'ten uzuna doğru, eşleşen devamların dağılımını önceki tahmine ekler. Ağırlık eşleşme sayısıyla artar. Üst sınır ve yumuşatma parametresi validation setinde 40 seçenek arasından belirlenir. Testten öğrenme veya test belgeleri arasında aktarım yoktur. [Kontrol testi](memory.py) dizin sonuçlarını doğrudan sayımla karşılaştırır.

[Alan sonuçları](corpus.csv) ve [ikili farklar](corpus-paired.csv) kayıt düzeyindeki JSON dosyalarından üretildi. %95 confidence interval'lar aynı kaydı her modelde birlikte örnekleyen, alan içinde 3.000 yeniden örneklemenin yüzdelikleridir. Kayıt bağımsızlığı varsayılır. Bu interval'lar seed değişkenliğini, model seçimini veya çoklu karşılaştırmaları kapsamaz.

## Eşit token bütçesiyle karşılaştırma

Her biri 8.192.000 tahmin hedefi ve aynı başlangıç ağırlıklarıyla eğitildi. Aynı belgeler aynı sırada sunuldu. Daha çok parçalayan tokenizer bu bütçede daha az metin gördü. Örgü-8K ve Örgü-16K, orijinal sözlüğün ilk 8.192 ve 16.384 girişini kullanır. bonur ve Trendyol için yalnızca tokenizer dosyaları alındı. Tüm sinir ağları rastgele başlatıldı.

| Tokenizer | İlk deneme | Bellekle |
|---|---:|---:|
| Örgü-52K | 1,9899 | 1,8183 |
| bonur | 2,0013 | 1,8244 |
| Min | 2,0023 | 1,8289 |
| BPE | 2,0128 | 1,8283 |
| Örgü-16K | 2,0384 | 1,8218 |
| Trendyol | 2,0586 | 1,8486 |
| Örgü-8K | 2,1295 | 1,8550 |

`seed` 42. [Ayrıntılar](pilot.csv). Uzun eğitim için Örgü ve standart BPE'ye ek olarak, kalanların validation loss değeri en düşük olanı seçildi. [Seçim kaydı](selection.json). Önceki tokenizer çalışmasındaki o200k bu karşılaştırmaya dahil edilmedi. Yaklaşık 200 bin çıkış sınıfı ortak çıkış katmanına sığmıyor.

## Yeniden üretme

Aşağıdaki tam eğitim komutlarını **ayrı, temiz bir proje kopyasında** çalıştırın. Var olan adımları tamamlanmış modeller yeniden eğitilmez. Kaydedilen kanıtları korumak için özgün çalışma dizininde sonuç dosyalarını değiştirmeyin. Gerekli girdiler proje kökündeki orgu.py, fetch.sh, models/bpe.json, models/lemmas.json ve lm altındaki Python, C++ ve bağımlılık dosyalarıdır. MLX Metal ve Apple Silicon kullanıldı. GPU işlemleri sonucu son basamaklarda değişiklik görülebilir.

```bash
uv venv --python 3.12
source .venv/bin/activate
uv pip install -r lm/requirements.txt
bash fetch.sh
mkdir -p lm/cache lm/runs
clang++ -O3 -std=c++17 -dynamiclib lm/ngram.cpp -o lm/cache/ngram.dylib
python lm/memory.py
python lm/corpus.py
python lm/reduce.py
python lm/codec.py ek bpe min bonur trend ek8 ek16
python lm/evaluate.py --prepare
python lm/train_queue.py
python lm/control.py lm/runs/corpus-ek-73
python lm/suffix.py lm/runs/corpus-*-73 lm/runs/pilot-*-42
python lm/finalize.py
python lm/novel.py
python lm/repeat.py
python lm/report.py
```

Aşağıdaki tam doğrulama tüm deneylerin ve yerel önbelleğin bulunmasını gerektirir. Sadece GitHub kopyasında `python lm/verify.py lm/runs/corpus-ek-73` kullanın.

```bash
shasum -a 256 -c lm/checksums.txt
python lm/verify.py lm/runs/corpus-*-73
python -m unittest
```

## Tekrarlanabilirlik ve karar

İlk kısa koşudan sonra dört tokenizer için iki ek başlangıç denendi. 42, 137 ve 911 seed'lerinde veri sırası aynı kaldı. Her seed için bağımsız rastgele ağırlıklarla başlandı. Aşağıdaki ilk üç sütun belleksiz ortalama BPB değerleridir.

| Tokenizer | 42 | 137 | 911 | Ortalama ± örnek standart sapma | Bellekli ortalama |
|---|---:|---:|---:|---:|---:|
| Örgü-52K | 1,9899 | 1,9938 | 1,9945 | **1,9927 ± 0,0025** | **1,8201** |
| Min | 2,0023 | 1,9954 | 2,0121 | 2,0033 ± 0,0084 | 1,8301 |
| BPE | 2,0128 | 1,9973 | 2,0113 | 2,0071 ± 0,0085 | 1,8246 |
| bonur | 2,0013 | 2,0112 | 2,0205 | 2,0110 ± 0,0096 | 1,8329 |

Belleksiz Örgü, bu üç kısa denemenin her birinde en düşük loss değerini verdi. Ortalama avantajı BPE'ye göre %0,72, bonur'a göre %0,91. Bellekli denemelerin birinde BPE birinci oldu. Üç seed ve tek veri sırası, farklı eğitim ölçekleri için kesin sıralama vermez. Uzun koşunun yalnızca bir başlangıcı var.

[Üç seed'in ölçümleri](repeats.json) sırasıyla belleksiz loss, bellekli loss, belleksiz kişi uyumu ve bellekli kişi uyumunu içerir. [Yeniden yükleme testi](verification.log) 18 modelin parametre sayısını, causality'yi ve tek örnekte cross-entropy hesabını denetler. Yedi kısa, sekiz tekrar ve üç uzun eğitimin toplamı 257.294.336 target tokendır. Aynı metinler farklı koşularda tekrar kullanıldı.

Bir sonraki ölçek için Örgü-52K'yı ana aday, Min'i kontrol olarak tutmak uygun. Örgü'nün BPE karşısındaki küçük avantajı tutarlı. Bellekli sürümün olasılık tahmini daha iyi, fakat kopyalama riski, ek depolama maliyeti ve kişi uyumu kaybı nedeniyle bellek isteğe bağlı.
