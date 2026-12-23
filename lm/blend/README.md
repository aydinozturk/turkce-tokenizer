# Örgü-88K v2 ile Türkçe veri karışımı deneyi

İki küçük modeli 2.048.000'er hedef tokenla sıfırdan eğittik. Projenin beş Türkçe test alanının dördünde web metni eklenen model daha düşük kayıp verdi. Alanların eşit ağırlıklı ortalaması **2,4534'ten 2,4206 bit/bayta** indi. Bu ölçümde düşük değer daha iyi. [Sayısal sonuçlar ve dosya özetleri](../../results/blend-73.json)

| Test | Kayıt | BİLGEM kontrolü | Web eklenmiş |
|---|---:|---:|---:|
| Vikipedi | 1.182 | 2,6121 | 2,5722 |
| IMST | 814 | 2,4107 | 2,3902 |
| OPUS | 1.403 | 2,6021 | 2,6109 |
| BOUN | 862 | 2,3714 | 2,3513 |
| CNN | 636 | 2,2704 | 2,1786 |

Kaynak başına ayrılan 32.768 hedef tokenlık doğrulamada üç web kaynağının ortalama kaybı %2,70 düştü. Dört BİLGEM kaynağının ortalama kaybı %0,73 arttı. Bu karşılaştırmada ölçü nats/token. En belirgin gerileme Synthetic-Web'de görüldü (%3,07). Bu pilot tek başlangıç tohumu (73), 13.465.000 parametre, 256 token bağlam, 500 AdamW adımı ve kaynak başına tek dosyadan örnekler kullanıyor. Önceden kullanılan testler, kısa metin seçimi ve sınırlı kaynak örneklemi genellemeyi kısıtlıyor. Sonuçlar MoE performansını veya ERP başarısını ölçmüyor.

## Veri ve karışım

Kontrol için [BİLGEM](../../v2/README.md) kaynaklarından %60 Synthetic-Web, %25 Synthetic-Stories, %10 Synthetic-Math ve %5 Wiki-Tr-Plus seçildi. Bunlar deney için seçilmiş token ağırlıklarıdır. İkinci modelde Synthetic-Web %30'a indi. Her biri %10 olmak üzere aşağıdaki üç Türkçe web kaynağı eklendi. 1.000 bloğun 700'ü iki eğitimde aynı konumda birebir aynı kaldı.

- EPFL [FineWeb2-HQ](https://huggingface.co/datasets/epfml/FineWeb2-HQ), tur_Latn, ODC-By.
- YTÜ CE Cosmos [Cosmos Turkish Corpus v1.0](https://huggingface.co/datasets/ytu-ce-cosmos/Cosmos-Turkish-Corpus-v1.0), CC BY 4.0.
- Mogan AI [Mogan Turkish Web](https://huggingface.co/datasets/moganai/mogan-turkish-web), ODC-By.

Sürümler ve dosya özetleri [fetch.py](fetch.py) içinde. Her BİLGEM kaynağındaki seçili dosyanın ilk 32 MiB içindeki tam kayıtları ve diğer kaynakların ilk Parquet parçası kullanılır. Metinler NFC ile normalleştirilir, filtrelenir ve Örgü ile kodlanır. Ham içerikler ve token dosyaları Git dışında tutulur. Web sayfalarının hakları ve kişisel veriler için ek inceleme gerekebilir. Web metinlerinin tamamının insan yazımı olduğu doğrulanmadı.

[Hazırlık kodu](build.py) BİLGEM'de belge özetine, webde alan adına göre doğrulama ayırır. Alan adı gruplaması yaygın .tr uzantılarını kapsayan yaklaşık bir kuraldır. İletişim bilgisi örüntüleri, webde Vikipedi kopyalarının kaynağı olan siteler, tekrarlı ve reklam niteliğinde metinler filtrelenir. Değerlendirme metinlerinin 32 baytlık başlangıçları taranır. Tam eşleşmeler ve sekiz içerik izinden en az altısını paylaşan yakın kopyalar elenir. Yedi doğrulama diliminde eğitimlerle ortak 32 tokenlık pencere sayısı sıfırdır. Beş eski test için bu son kontrol yerine başlangıç izi filtresi uygulanmıştır. Bu önlemler her alıntıyı yakalamaz.

## Tekrar çalıştırma

Apple Silicon üzerinde proje kökünde, önceki deneylerden kalan `data/orgu-v2/exclude.txt`, `data/orgu-v2/work/holdout.json` ve `lm/cache/common.json` gerekir. C++17, MLX ve proje bağımlılıklarını kullanın. Hazırlık mevcut pilot dizininin üzerine yazmaz.

```sh
.venv/bin/python lm/blend/fetch.py
.venv/bin/python lm/blend/build.py
.venv/bin/python -m unittest discover -s lm/blend
.venv/bin/python lm/blend/compare.py --seed 73
.venv/bin/python lm/evaluate.py --split test lm/runs/cmp-*-orgu88v2-73
```

Karışım özeti ve yedi doğrulama ölçümü `data/blend/pilot/` altına, eski testin satır bazında ölçümleri ilgili `lm/runs/` dizinlerine yazılır. Her eski test alanında toplam bit sayısını toplam UTF-8 baytına bölüp beş sonucu eşit ağırlıkla ortalayın. Ek tohumlar için sadece son iki komutu farklı bir tohumla tekrarlayın.

## Yerel web aday paketi

`pack_web.py` daha önce doğrulanan yedi açık örneği, pilot manifestini ve test özetlerini kullanır. Ağdan dosya indirmez. Üç Parquet dosyasının tamamını Cosmos, Mogan, FineWeb2-HQ sırasında tarar. Pilot doğrulama sitelerini ayırır, her site grubuna toplam 40.000 token sınırı uygular. Ortak testlerde ve pilot doğrulama dosyalarında geçen 32 tokenlık dizileri içeren belgeleri eler. Tam belgeleri Örgü-88K v2 ile BOS ve EOS dahil kaydeder. `data/blend/web-v1` varsa üzerine yazmaz.

```sh
.venv/bin/python lm/blend/pack_web.py
.venv/bin/python lm/pretrain/preflight.py web data/blend/web-v1
.venv/bin/python lm/pretrain/preflight.py pilot data/blend/pilot
.venv/bin/python lm/pretrain/test_preflight.py
```

Bu aday paket pilot eğitim örnekleriyle örtüşebilir. Pilot tokenlarını ayrıca eklemeyin. BİLGEM kaynaklarıyla ortak kopyaları ve tam doğrulama kümesini birleştirmeden önce kontrol edin. Mevcut yoğun eğitim betiği yalnız sabit BİLGEM parçalarını kullanır.
