# Örgü-52K • Türkçe tokenizer araştırması

**Sonuç** — 4.252 metinlik son testte üç kümenin yüzdesel token tasarrufuna eşit ağırlık verildiğinde Örgü, dört karşılaştırma modelini geçti. Türkçe kuralları kapalı Min sürümüyle aynı sayıda token üretti. Sonraki aşamada [küçük Türkçe dil modelleri eğitildi ve karşılaştırıldı](lm/README.md).

[Bilge-9B-base sözlüğüyle ek deney](BILGE.md) · [Bilge ile geliştirilmiştir](https://bilge.gov.tr/license)

## Son test

Her hücre aynı metinler için toplam token sayısını gösterir. Düşük değer daha iyi. Kontrol tokenları eklenmedi.

| Tokenizer | Sözlük¹ | Vikipedi (1.185) | IMST (1.091) | OPUS (1.976) | Toplam |
|---|---:|---:|---:|---:|---:|
| Örgü ve Min | 52.000 | **270.255** | 12.834 | 18.665 | **301.754** |
| Standart BPE | 52.000 | 272.641 | 12.952 | 18.881 | 304.474 |
| bonur GPT-2 Türkçe | 52.000 | 291.829 | **12.582** | **18.286** | 322.697 |
| Trendyol v1.0 | 44.312 | 347.122 | 15.932 | 22.094 | 385.148 |
| o200k_base | 200.019 | 362.148 | 18.539 | 25.049 | 405.736 |

¹ Kütüphanenin bildirdiği boyut, o200k için ID aralığı. Örgü'nün üç kontrol ID'si ayrıca ayrıldı. Aynı veri, ön bölme ve sözlükle kontrollü karşılaştırma yalnızca BPE, Min ve Örgü arasında yapıldı.

| Referans | Örgü'nün ortalama token tasarrufu | %95 aralık |
|---|---:|---:|
| Standart BPE | %0,977 | %0,899 – %1,056 |
| bonur | %1,106 | %0,786 – %1,440 |
| Trendyol | %19,036 | %18,683 – %19,386 |
| o200k_base | %27,211 | %26,832 – %27,570 |

Her kümede 100 × (1 − Örgü toplamı / referans toplamı) hesaplanıp üç sonuç ortalandı. Toplam token üzerinden tek oran uzun Vikipedi metinlerine çok ağırlık verirdi. Özet ölçüt sonuçlar görüldükten sonra seçildi. Küme içinde eşleştirilmiş kayıtları yerine koyarak 5.000 kez örnekledik. Yüzdelik aralıklar kayıtların bağımsızlığını varsayar. Eğitim ve alan seçimi belirsizliğini kapsamaz. Küme bazlı aralıklar 2.000 tekrarla results/savings.json dosyasında.

bonur IMST ve OPUS'ta yaklaşık %2 avantajlı. Örgü'nün Python uygulaması son testte yaklaşık 0,41 saniye, standart BPE 0,29 saniye sürdü. Tek geçiş, önbellek kısmen sıcak. Tüm yöntemler altı kümedeki 6.808 kaydı hatasız geri oluşturdu. Ölçüm öncesi kayıt başı ve sonu boşluklar temizlendi. Ham boşluklar, emoji ve birleşik Unicode ayrıca birim testinde denendi.

## En az token garantisi

Ön bölücü metni GPT-2 ByteLevel parçalarına ayırır. Her parçanın bayt gösteriminde her sözlük eşleşmesi i konumundan j konumuna bir kenardır. Aho-Corasick tüm eşleşmeleri bitiş sırasıyla verir. D(0)=0 ve D(j)=min[D(i)+1] alınır. Her geçerli bölünme böyle bir son kenarla biter. Daha kısa bir ön yol olsaydı onu kullanarak bütün yolu kısaltabilirdik. Dolayısıyla konuma göre tümevarımla D(j) minimumdur. Tüm 256 bayt sözlükte bulunduğundan yol daima vardır. Bağımsız parçaların minimumları toplanır. Aynı sözlükteki standart BPE de geçerli bir yol olduğundan Örgü ondan fazla token üretemez.

Bu garanti yalnızca sabit sözlük ve ön bölme altında geçerlidir. Eşit token sayısında, tek başına çözüldüğünde değiştirme karakteri içeren parçalara 100 ceza, ilk konumdaki bilinen lemmaya 20 ve listedeki eke 10 ödül verilir. Bu sezgisel tercihler minimumu değiştirmez. Örneğin “ öğrencilerimizden” iki parçaya ayrılır, “ öğrenci” ve “lerimizden”. İngilizce kesme işareti kuralları “İstanbul'daki” içinde “'d” üretebilir.

## Dilbilgisi kontrolü ve geliştirme

BOUN testinde en az üç harfli sözlük biçimiyle başlayan, daha uzun, alfabetik 2.920 farklı sözcük ve lemma çifti seçildi. Başına bir boşluk eklenmiş sözcükte lemma sonunda bir token sınırı arandı. Min 642, BPE 713, Örgü 948 (%32,5), bonur 658, Trendyol 1.113, o200k 1.357 eşleşme verdi. Örgü'nün dil kuralları Min'e göre 306 ek sınır yakaladı. Bu ölçü tüm eklerin doğruluğunu veya ses değişimlerini değerlendirmez. Daha çok parçalama eşleşmeyi kolaylaştırabilir.

İlk sürümde Vikipedi, BOUN ve CNN geliştirme sonuçları incelendi. Haberlerde bonur'a göre %8,28 fazla token kullanıldığı için web ve haber eğitimi genişletildi. Son sürümde aynı haber kümesinde %2,63 tasarruf görüldü. Bunlar geliştirme bulgularıdır. İki haber kaynağı örtüşebilir. Son test için ayrı Vikipedi dilimi, IMST ve OPUS kullanıldı. Eğitimde 175.076 benzersiz kayıt ve 217.003.968 Unicode karakteri var. İlk 100 karakteri değerlendirme kaydıyla aynı olan eğitim kayıtları çıkarıldı. Yakın kopyalar, gömülü alıntılar ve dış modellerin eğitim verileri için sızıntı dışlanamaz.

## Çalıştırma

Python 3.12 ve uv ile proje dizininde hazır modeli deneyin.

```sh
uv venv --python 3.12
uv pip install -r requirements.txt
.venv/bin/python orgu.py "Türkçenin güzelliklerinden"
.venv/bin/python -m unittest
```

Yeniden eğitim ve ölçüm aşağıdaki komutlarla yapılır. Eğitim yerel model dosyalarını yeniler. o200k ilk kullanımda indirilir.

```sh
bash fetch.sh
.venv/bin/python train.py
shasum -a 256 -c results/data.sha256
.venv/bin/python bench.py
.venv/bin/python summary.py
```

```python
from orgu import Orgu52
tok = Orgu52()
ids = [tok.bos, *tok.encode("Merhaba dünya!"), tok.eos]
assert tok.decode(ids[1:-1]) == "Merhaba dünya!"
```

LLM için vocab_size=52003, BOS=52000, EOS=52001, PAD=52002. Girişler düz metindir. Kontrol ID'lerini uygulama ekler ve çözmeden önce ayırır. Tek bir token eksik UTF-8 baytları içerebilir. Diziyi birlikte çözün. models/bpe.json tek başına standart BPE çalıştırır. Örgü için orgu.py ve models/lemmas.json da gereklidir. Eğitimden önce bu üç dosyanın sürümünü sabitleyin. Bu deneylerin ayrıntıları [dil modeli raporunda](lm/README.md).

## Kaynaklar

- Eğitim için [Türkçe Vikipedi](https://huggingface.co/datasets/wikimedia/wikipedia), [BOUN](https://universaldependencies.org/treebanks/tr_boun/index.html) eğitim bölümü, [haber başlıkları](https://huggingface.co/datasets/yankihue/turkish-news-categories), [Mogan web](https://huggingface.co/datasets/moganai/mogan-turkish-web) ve [2024 haberleri](https://huggingface.co/datasets/denizzhansahin/Turkish_News-2024) kullanıldı. Lemma listesi BOUN eğitim bölümünden türetildi (CC BY-SA 4.0).
- Değerlendirme için ayrıca [CNN](https://huggingface.co/datasets/denizzhansahin/Turkish_News_CNN-News-2024), [IMST](https://universaldependencies.org/treebanks/tr_imst/index.html) (CC BY-NC-SA 4.0, yalnızca test) ve [OPUS-100](https://huggingface.co/datasets/Helsinki-NLP/opus-100) İngilizce–Türkçe testinin Türkçe tarafı kullanıldı.
- Referanslar [bonur](https://huggingface.co/bonur/gpt2-turkish-tokenizer), [Trendyol](https://huggingface.co/Trendyol/Trendyol-LLM-7b-chat-v1.0) ve tiktoken o200k_base. Kaynak sürümleri fetch.sh içinde. Araştırma yereldir. Ticari kullanım veya dağıtım için kaynak hakları ayrıca incelenmelidir.
