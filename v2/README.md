# Örgü-88K v2 eğitimi

Örgü-88K v2, BİLGEM'in dört açık veri setindeki metinlerden öğrenilen bağımsız bir bayt sözlüğüdür. Eğitim başlangıcında yalnızca 256 tek bayt vardır. Bilge-9B sözlüğü, birleştirme kuralları ve model ağırlıkları eğitim girdileri arasında yoktur. 87.997 metin parçasına üç kontrol kimliği eklenir. Eski 88K modellerin kimlikleri bu sürümle uyumsuzdur.

## Sonuçlar

Bilge-9B-base tokenizerına karşı alanlara eşit ağırlık verildiğinde önceki ana testte **%10,96**, BİLGEM verilerinden ayrılan yeni testte **%22,60** daha az token ürettik. Bu oranlar modelin cevap kalitesini ölçmez. [13,465 milyon parametreli dil modeli deneyinde](../lm/EQUAL.md#bağımsız-örgü-88k-v2-ile-ek-deney) v2, Bilge tokenizerlı modele göre %0,63 daha düşük kayıp verdi. İki eski Örgü sürümü bu ölçütte v2’yi geçti.

| Tokenizer | Önceki test (4.252 kayıt) | Yeni test (4.000 kayıt) | Kök sınırı / 2.920 |
|---|---:|---:|---:|
| Bilge-9B-base | 285.486 | 1.075.442 | 503 |
| Örgü-52K | 301.754 | 1.177.004 | **948** |
| Örgü-88K v1 | 284.267 | 1.088.566 | 730 |
| **Örgü-88K v2** | **249.049** | **825.356** | 883 |

[Ham ölçümler](../results/orgu88-v2.json) 11 kümedeki 13.866 kaydın tamamında sıfır geri çözme hatası gösteriyor. V2 her kümede Bilge'den daha az token üretti. Kök sınırı testi yalnızca seçili sözcüklerde lemma sonunda token sınırı olup olmadığını ölçüyor.

| Alan | Bilge | Örgü-88K v2 | Tasarruf |
|---|---:|---:|---:|
| Vikipedi (wiki2) | 255.930 | 222.415 | %13,10 |
| IMST | 12.016 | 10.828 | %9,89 |
| OPUS | 17.540 | 15.806 | %9,89 |
| Wiki-Tr-Plus | 180.818 | 148.177 | %18,05 |
| Synthetic-Math | 319.995 | 238.233 | %25,55 |
| Synthetic-Stories | 310.227 | 229.181 | %26,12 |
| Synthetic-Web | 264.402 | 209.765 | %20,66 |

İlk üç alanda %95 aralık %10,54–11,35. Son dört alanda %22,37–22,83. Alan başına 100 × (1 − v2 toplamı / Bilge toplamı) hesaplayıp yüzdelerin ortalamasını aldık. Tablodaki toplamlar uzun belgelerden daha fazla etkilenir. Eşleştirilmiş 5.000 yeniden örnekleme yalnızca kayıt belirsizliğini kapsar. Önceki testler geliştirme sürecinde görülmüştü. Yeni test, eğitimle aynı kaynaklardan ayrılan her grupta 1.000 farklı kaydın ilk 1.500 karakterinden oluşuyor. BİLGEM'in kendi eğitim karışımıyla örtüşme bilinmiyor. Bu yüzden yeni testteki yüksek oranı genel Türkçeye taşımıyoruz.

### Sözlük ve bölme kurallarının etkisi

[Kontrol deneyinde](../results/orgu88-v2-ablation.json) bağımsız bir dinamik programlama uygulamasıyla sayıları tekrar hesapladık. Aşağıdaki değerler önceki ana testin toplamlarıdır.

| Bölme yöntemi | Bilge sözlüğü | V2 sözlüğü |
|---|---:|---:|
| Bilge ön bölmesi içinde en kısa yol | 283.169 | 307.049 |
| Tüm metinde en kısa yol | 283.119 | 249.049 |

İki sözlükte de tüm metni serbestçe böldüğümüzde v2 alan ortalamasında %10,18 daha az token kullanıyor. İkisine de Bilge'nin ön bölme kuralını dayattığımızda v2 %7,66 daha çok token kullanıyor. V2'nin sözlüğü ve bölme kuralı birlikte değerlendirilmeli. Örneğin başında boşluk bulunan ` var mı?` tek token olabiliyor. İçinde iki sözcük arasında boşluk olan parçalar çıkarıldığında v2 toplamı 258.485'e çıkıyor. Bu parçaları kullanmanın alan ortalamasındaki katkısı %3,49. Kontrolü `python v2/ablation.py` ile tekrarlayabilirsiniz.

### Eğitim kapsamı

[14.574.070 kaydın](../results/orgu88-v2-data.json) 120.008'i kısa, 167'si geçersiz karakterli, 103.567'si iz eşleşmesi nedeniyle çıkarıldı. Kalanlarda tam metin özeti tekrarı saptanmadı. 35.660 kaydı ayırdık. 14.314.668 kayıttan 68.288.357.022 baytı saydık. 195.828 adaydan seçim yapıldı. Sözlükte sözcükler arası boşluk içeren 6.000 parça var.

## Kullanım

Depo kökünde Python 3.12 ve temel gereksinimlerle çalışır. Hazır sözlük için RunPod veya Hugging Face hesabı gerekmez.

```sh
python orgu.py --size 88-v2 "İstanbul'daki öğrencilerimizden haber var mı?"
```

```python
from orgu import Orgu88V2
tok = Orgu88V2()
s = "Türkçenin güzelliklerinden"
ids = tok.encode(s)
assert tok.decode(ids) == s
print([tok.decode([i]) for i in ids])
```

BOS 87.997, EOS 87.998 ve PAD 87.999 kimliklerini uygulama ekler. Düz metin bunları üretemez. Tek başına bir token eksik UTF-8 içerebilir. Kayıpsız dönüş için dizinin tamamını çözün.

## Yöntem

1. [İndirme](download.py) dört veri setinin sürümünü sabitler ve her dosyanın SHA-256 özetini denetler. 145 JSON/JSONL dosyasının tümü taranır. Test metinlerinin ilk 32 baytının sayısal izleri yerelde oluşturulur. 32 bayttan kısa örnekler bu filtreye girmez.
2. [Hazırlık](prepare.py) baştaki ve sondaki boşlukları temizler. 100 bayttan kısa, NUL veya Unicode değiştirme karakteri içeren ve test parmak izlerinden biriyle herhangi bir konumda eşleşen kayıtları çıkarır. 128 bit BLAKE2b özeti ile aynı metinleri tekilleştirir. Özetin ilk 64 bitinin 400'e bölümünden kalan sıfırsa kayıt doğrulamaya ayrılır. Bu yöntem yakın kopyaları veya alıntıların tamamını eleyemez. Yaygın başlangıçlar nedeniyle bazı ilgisiz kayıtlar da elenebilir.
3. [Parça sayımı](count.cpp) ASCII boşluklarında ayırır. Tek ön boşluğu sözcüğe bağlar. Noktalama sözcükte kalabilir. Üst sınır sözcükte 64, boşluk dizisinde 16, sözcük çiftinde 32 bayttır. Her kaynağın metin baytı toplamına göre sayımlar ölçeklenir. Hedef ağırlıklar web %35, ansiklopedik metin %30, hikâye %28 ve matematik %7. Bu tercih en büyük kaynağın diğerlerini bastırmasını azaltır. İki sözcüklü adaylar için dosya grubu başına sırasıyla her 128, 4, 64 ve 32 kayıttan biri kullanılır. Sayımlar örnekleme adımıyla çarpılır.
4. [Birleştirme](merge.cpp) ağırlıklı sıklığı en az sekiz olan en sık iki milyon parçayı tutar. [Bayt çifti eğitimi](bpe.cpp) 165 bin aday hedefler. [Seçim](select_vocab.py) ilk 6 bin uygun sözcük çiftini ve başta boşluksuz biçimleri havuza ekler. 40 bayttan uzun, en az altı ardışık rakam, e-posta ayıracı veya URL protokol ayıracı içeren adaylar elenir. Sık sözcüklerin boşluksuz biçimleri %2 ek ağırlık alır. Önceki deneydeki genel [eleme algoritması](../prune_bilge.cpp) yalnızca bu adayları ve frekansları okur. Her adımda toplam token sayısını en az artıracak parçayı siler. Adayları küresel olarak en iyi sözlüğe dönüştürdüğü garanti edilmez.
5. [Kodlayıcı](../orgu.py) metnin tüm UTF-8 baytlarında sözlük eşleşmelerini tarar. Dinamik programlama en kısa diziyi seçer. Eşitliklerde eksik UTF-8 cezalandırılır ve Türkçe kök-ek tercihleri uygulanır. Bu aşamada BOUN eğitiminden gelen [lemma listesi](../NOTICE.md) kullanılır. `Orgu88V2(morphology=False)` kök-ek tercihlerini kapatır. Bir token sözcük sınırlarını aşabilir. Bu nedenle sayı kazancı yalnızca sözlük içeriğine bağlanamaz.

## Kaynaklar

BİLGEM-AI imzalı [Wiki-Tr-Plus](https://huggingface.co/datasets/BILGEM-AI/BILGE-Wiki-Tr-Plus) veri kartında CC BY 4.0, [Synthetic-Web](https://huggingface.co/datasets/BILGEM-AI/BILGE-Synthetic-Web), [Synthetic-Stories](https://huggingface.co/datasets/BILGEM-AI/BILGE-Synthetic-Stories) ve [Synthetic-Math](https://huggingface.co/datasets/BILGEM-AI/BILGE-Synthetic-Math) kartlarında Apache 2.0 belirtiliyor. Sürüm kimlikleri [indirme betiğinde](download.py). Metinleri temizledik, sayımları ağırlıklandırdık ve yeni bir sözlük öğrendik. Ham kayıtlar ve test örnekleri depoya dahil edilmez. Bu dört kaynağın Bilge-9B'nin bütün eğitim verisi olduğu varsayılmadı.

## Yeniden üretme

Eğitimde Linux x86-64, Python 3.12, g++ 13 ve C++17 kullanıldı. Tüm komutlar depo kökünden çalıştırılır. Eğitim aşaması GPU kullanmaz. Ham dosyalara yaklaşık 70,46 GB ve geçici sayımlara ek disk alanı gerekir.

1. Yerelde [test verilerini](../TOKENIZER.md#çalıştırma) hazırlayın. Hazır data/test.json ve data/wiki.parquet varsa yeniden eğitim gerekmez. Temel proje gereksinimleriyle `python v2/exclude.py` çalıştırın. 8.204 parmak izi içeren data/orgu-v2/exclude.txt dosyasının SHA-256 değeri `e6738f0c4594b29521e118c1c23a2778655e9f37b30a38c65df92aa847755b14`.
2. Ayrı bir eğitim makinesinde yalnızca v2 dizini, prune_bilge.cpp ve aynı göreli yolda exclude.txt yeterli. Eğitim ortamında `python -m pip install -r v2/requirements.txt` ve `bash v2/train.sh` çalıştırın.
3. models/orgu88-v2.json, data/orgu-v2/work/holdout.json ve data/orgu-v2/work/train.json dosyalarını yerel kopyaya alın. Son dosyanın rapor kopyası [burada](../results/orgu88-v2-data.json).
4. Dört tokenizerı tekrar kıyaslamak için [önceki Bilge tabanlı 88K sürümünü](../BILGE.md#çalıştırma) hazırlayın. Yerelde `python v2/evaluate.py` ve `python -m unittest` çalıştırın. Karşılaştırma için Bilge erişimi gerekir. V2'nin eğitimi ve kullanımı için bu erişim gerekmez.
