# Bilge-9B-base sözlüğüyle Örgü-144K deneyi

[Bilge ile geliştirilmiştir](https://bilge.gov.tr/license) · 15 Aralık 2026

**Aynı sözlük ve aynı ön bölmeyle daha az token elde ettik.** [TÜBİTAK BİLGEM’in tokenizer dosyasındaki](https://huggingface.co/BILGEM-AI/Bilge-9B-base/tree/80a1afcddd45b33cebad7924d3233316d33dde88) 144.000 kimliği koruduk. 256 özel kimliği düz metinden çıkardık. Bilge'nin standart BPE birleştirmeleri yerine [Örgü'nün en kısa yol algoritmasını](TOKENIZER.md#en-az-token-garantisi) uyguladık. Örneğin başında boşluk bulunan ` patlıcanı` için Bilge ` pat | lı | c | anı`, Örgü-144K ` patlıcan | ı` üretti. Dikey çizgiler ayrım yerlerini gösteriyor.

| Yöntem | Vikipedi | IMST | OPUS | Toplam token | Kök sınırı / 2.920 |
|---|---:|---:|---:|---:|---:|
| Bilge BPE | 255.930 | 12.016 | 17.540 | 285.486 | 503 |
| Min-144K | 253.882 | 11.929 | 17.358 | 283.169 | 466 |
| Örgü-144K | 253.882 | 11.929 | 17.358 | 283.169 | 729 |
| Örgü-52K | 270.255 | 12.834 | 18.665 | 301.754 | 948 |

[Önceki deneyin](TOKENIZER.md) 4.252 son test kaydında toplam tasarruf Bilge'ye göre **%0,81**. Üç alandaki tasarruf yüzdelerinin eşit ağırlıklı ortalaması **%0,854** (%95 aralık %0,780–0,929). Her alanda eşleştirilmiş kayıtları 5.000 kez yerine koyarak örnekledik. Aralık yalnızca kayıt örnekleme belirsizliğini kapsıyor. Altı kümenin tamamında 6.808 metin her yöntemle birebir geri çözüldü. Bilge'nin eğitim verisiyle örtüşmeyi doğrulamadık.

BOUN testinde sözcüğün başıyla birebir eşleşen, en az üç karakterlik ve sözcükten kısa lemmaların sonunda token sınırı aradık. Bu ölçüt tek tokenlık çekimli sözcüklere puan vermez. Min ve Örgü her kayıtta aynı sayıda token üretti. Eşit uzunluktaki yollar arasından Türkçe kök ve ekleri tercih etmek 263 ek isabet sağladı. Ön bölme ve sözlük sabitken düz metinde token sayısı açısından her ön parçanın alt sınırına ulaştık.

## Model kararı

Örgü-144K, Örgü-52K'ya göre alan ortalamasında %6,704 tasarruf sağlıyor. Bu karşılaştırmada sözlük ve ön bölme de değişiyor. Aynı gömme boyutunda giriş tablosu yaklaşık 2,77 katına çıkar. [11M modelin](lm/README.md) mevcut ağırlıkları Örgü-52K kimliklerine bağlı. Bilge-9B'de ise kimlikler korunsa bile giriş dizileri değişebilir. Hazır modelin kalitesine, çalışma hızına veya bellek kazancına ilişkin bir ölçüm yapmadık.

Önerilen sonraki deney, Bilge BPE, Min-144K ve Örgü-144K ile aynı ham metinde, aynı mimari ve birkaç başlangıçla küçük modeller eğitmek. Ayrı bir test kümesinde bit/bayt, kişi uyumu, bayt/saniye ve tepe belleği karşılaştırılmalı. Küçük model bütçesi sabitse Örgü-52K ile eşit toplam parametreli bir kontrol de gerekli.

## Yeniden üretme

Proje kökünde [kurulumdan](README.md#hızlı-başlangıç) sonra mevcut test dosyalarını kullanın. Eksikse [veri hazırlama adımlarını](TOKENIZER.md#çalıştırma) ayrı bir çalışma kopyasında uygulayın. Test metinleri ve Bilge sözlüğü depoda dağıtılmıyor. İlk indirme için [model erişimi](https://huggingface.co/BILGEM-AI/Bilge-9B-base) olan Hugging Face oturumu gerekli.

```sh
.venv/bin/python bench_bilge.py
```

[Betik](bench_bilge.py) yalnızca tokenizer.json indirir, sürümü ve SHA-256 özetini denetler. Kontrol dizgilerini düz metin olarak işler, başlangıç tokenı eklemez. [Ölçüm çıktısı](results/bilge.json) geliştirme kümelerini de içerir.

Bilge açık ağırlıklı, lisansı [bilge-community-1.0](https://bilge.gov.tr/license). Apache 2.0'a ek koşullar içeriyor. Sözlüğü projenin MIT lisansına dahil saymıyoruz. Sözlük veya türev model yayımlanmadan önce lisans, NOTICE, atıf, adlandırma ve kullanım koşulları ayrıca değerlendirilmeli. Yalnız tokenizer dağıtımının kapsamı lisans metninde ayrıca açıklanmıyor. [Diğer kaynakların koşulları](NOTICE.md) da geçerli.

## 64K ve 80K sözlük seçimi

[Seçim betiği](prune_bilge.py) ve [C++17 uygulaması](prune_bilge.cpp) her adımda eğitim metinlerine en az ek token getiren parçayı çıkarıyor. Eşitlikte büyük kimlik önce eleniyor. Bir parça çıkarıldığında, onu içerebilen tüm ön parçalar için alternatif bölünmeler ve maliyetler yeniden hesaplanıyor. Böylece bir sonraki adım güncel maliyetleri kullanıyor. Bu açgözlü yöntem, belirli bir boyut için olası tüm sözlükler arasında en iyisini bulmayı garanti etmiyor.

Toplam boyutlara 256 özel kimlik ve 256 tek bayt dahil. Her seçimde 64K, 80K'nın alt kümesi. Kalan kimlikler sıralanıp sıfırdan numaralandırılıyor. Bu nedenle küçük sürümlerin çıktılarını Bilge-9B veya Örgü-52K ağırlıklarına doğrudan vermeyin.

### İlk deney

Örgü-52K ile aynı 175.076 eğitim kaydından 1.113.738 farklı ön parça elde edildi. Bağımsız Python sayımında Örgü-144K ile 42.499.324 token çıktı. Eleme maliyeti 80K için 181.876 ve 64K için 616.702 ek tokendı. İki toplam da yeniden kodlamayla doğrulandı.

| Sözlük | Vikipedi | IMST | OPUS | Toplam | Bilge'ye göre alan ortalaması | Kök sınırı |
|---|---:|---:|---:|---:|---:|---:|
| Bilge 144K | 255.930 | 12.016 | 17.540 | 285.486 | — | 503 |
| Örgü-80K | 256.141 | 11.991 | 17.513 | 285.645 | +%0,093 | 733 |
| Örgü-64K | 260.308 | 12.186 | 17.856 | 290.350 | −%1,642 | 779 |

Pozitif oran tasarruf anlamına geliyor. [İlk sonuçlarda](results/bilge_compact.json) Örgü-80K için %95 aralık −%0,007 ile +%0,196 arasında. Alan ortalamasında üstünlük belirsiz. Toplamda Bilge 159 token önde. Örgü-64K için aralık −%1,795 ile −%1,492 arasında.

### Genişletilmiş deney

İlk sonuçları gördükten sonra Vikipedi ağırlığını artırdık. Aynı karıştırmada [69000, 149000) aralığını ekledik. İlk 100 karakter filtresi ve tekilleştirme sonrası 254.080 eğitim kaydı kaldı. İlk test artık keşif amaçlı. Ayrı kontrol için [64000, 69000) diliminden 3.058 Vikipedi kaydı ayırdık. Bu kayıtlar seçim verisinden aynı filtreyle çıkarıldı.

| Sözlük | Vikipedi | IMST | OPUS | İlk üç alan toplamı | Yeni Vikipedi | Kök sınırı |
|---|---:|---:|---:|---:|---:|---:|
| Bilge 144K | 255.930 | 12.016 | 17.540 | 285.486 | 675.595 | 503 |
| Örgü-80K | 255.589 | 12.017 | 17.531 | 285.137 | 674.650 | 736 |
| Örgü-64K | 258.608 | 12.265 | 17.919 | 288.792 | 682.830 | 814 |

[İkinci deneyde](results/bilge_expanded.json) 80K sözlük %44,4 daha küçük. İlk üç alanın toplamında 349 token kazandı. Alan ortalaması +%0,059 (%95 aralık −%0,045 ile +%0,165). Yeni Vikipedi diliminde 945 token kazandı, tasarruf %0,140 (%95 aralık %0,079 ile %0,199). Bu bulgu Vikipedi ile sınırlı. Örneğin CNN geliştirme kümesinde 143 token daha fazla üretti. 64K her üç alanda ve yeni dilimde de Bilge'den daha çok token gerektirdi. 9.866 kayıtta geri çözme hatası görülmedi.

### Çalıştırma

Yukarıdaki kuruluma ek olarak eğitim dosyaları ve C++17 derleyicisi gerekir. Yerel seçim listeleri data/bilge altında tutulur. JSON dizisinde her yeni kimliğin karşılığı özgün Bilge kimliğidir. Boyut azaltımı modelin gömme tablosu için geçerlidir. Bu araştırma betiği başlangıçta tam tokenizer dosyasını da yükler.

```sh
.venv/bin/python prune_bilge.py
.venv/bin/python bench_bilge.py --compact
.venv/bin/python prune_bilge.py --expanded
.venv/bin/python bench_bilge.py --expanded
.venv/bin/python -m unittest
```

```python
from orgu import OrguBilge, load_base

base = load_base()
for size in (64000, 80000):
    tok = OrguBilge(base, size=size, expanded=True)
    text = "Ankara’daki öğrencilerimizden haber var mı?"
    ids = tok.encode(text)
    assert tok.decode(ids) == text
    print(size, len(ids))
```

## En küçük sözlük araması

**84.629 kimlik**, denediğimiz iki eleme sıralamasında da yedi kümenin her birinde Bilge'den daha az token üreten ilk ortak boyut. 144.000'e göre %41,23 daha küçük. Daha geniş bir fark için 88K tercih edilebilir. Sonuçlar dil modeli başarısını ölçmüyor.

İlk ölçüt iki seçimde de Vikipedi (wiki2), IMST ve OPUS kümelerinin her birinde Bilge'yi geçmek ve bu üç alanın eşit ağırlıklı ortalama tasarrufunun %95 aralığının sıfırın üzerinde kalmasıydı. Aşağıdaki yüzdeler bu ortalamayı gösteriyor. Bilge'nin üç kümedeki toplamı 285.486 token.

| Boyut | İlk seçim toplamı | İlk seçim tasarrufu | Genişletilmiş toplam | Genişletilmiş tasarruf |
|---|---:|---:|---:|---:|
| 72K | 287.549 | −%0,551 | 286.637 | −%0,663 |
| 76K | 286.514 | −%0,157 | 285.806 | −%0,247 |
| 80K | 285.645 | +%0,093 | 285.137 | +%0,059 |
| 84K | 284.984 | +%0,325 | 284.629 | +%0,280 |
| 88K | 284.492 | +%0,482 | 284.267 | +%0,448 |

[Boyut taramasında](results/bilge_sweep.json) ilk ölçütün ortak eşiği **81.203**. 81.202'de ilk seçim wiki2'de iki token geride kaldı. 81.203'te iki token öne geçti. Ancak ilk seçimde wiki3 ve genişletilmiş seçimde CNN gibi başka kümelerde bu üstünlük korunmadı.

Daha sıkı bir kontrol olarak önceki yedi kümenin her birinde iki seçimde de daha az token üretme koşulunu ekledik. 84K yalnızca genişletilmiş seçimde CNN'de 14 token geride kaldı. Bu kümede 84.628'de Bilge ile eşitlik (186.306), 84.629'da ise iki token avantaj (186.304) görüldü. Bu kadar küçük bir fark, CNN'de istatistiksel üstünlük göstermiyor. İstenen dört boyut içinde yedi kümenin tümünü geçen tek seçenek **88K**.

Her seçimde küçük sözlük büyük olanın alt kümesi. En kısa yol kullanıldığından büyüyen sözlük hiçbir metinde token sayısını artıramaz. Aynı yeniden örneklemelerle hesaplanan tasarruf ve alt sınır da düşemez. Bu özellik sayesinde iki eşik de ikili aramayla bulundu. Kesin sınırlar yalnızca bu veriler ve eleme sıralamaları için geçerli. İki eğitim kümesi büyük ölçüde örtüşüyor. Aralıklar boyut seçiminin belirsizliğini kapsamıyor.

### Yeni Vikipedi kontrolü

Eşikleri belirledikten sonra karıştırılmış Vikipedi'nin [149000, 154000) diliminde 300 karakterden uzun kayıtların ilk 1.500 karakterini aldık. Her iki seçim verisiyle, önceki testlerle veya kendi içinde ilk 100 karakteri eşleşenleri dışladık. Kalan 3.031 kayıtta Bilge 659.917 token üretti. [Doğrulama sonuçları](results/bilge_validation.json) aşağıda. Bu kontrol yalnızca Vikipedi için ek kanıt sağlıyor.

| Boyut | İlk seçim | Genişletilmiş seçim |
|---|---:|---:|
| 81.203 | 660.078 | 658.537 |
| 84.000 | 658.956 | 657.638 |
| 84.629 | 658.716 | 657.487 |
| 88.000 | 657.713 | 656.735 |

84.629 için tasarruf ilk seçimde %0,182 (%95 aralık %0,102–0,247), genişletilmiş seçimde %0,368 (%0,323–0,414). Yeni kayıtlarda geri çözme hatası görülmedi.

### Taramanın tekrarı

Yukarıdaki iki seçim komutunu güncel prune_bilge.py ile çalıştırdıktan sonra aşağıdaki adımları uygulayın. Tam eleme sıralamaları yerelde data/bilge altında tutulur. Ara boyutlar bu listelerden yüklenir.

```sh
.venv/bin/python sweep_bilge.py
.venv/bin/python validate_bilge.py
.venv/bin/python -m unittest
```

```python
from orgu import OrguBilge, load_base

tok = OrguBilge(load_base(), size=84629, expanded=True)
text = "Öğrencilerimizden haber aldık."
assert tok.decode(tok.encode(text)) == text
```
