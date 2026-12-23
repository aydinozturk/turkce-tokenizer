# Örgü ile araç çağrısı eğitimi

Bu dizin yerel ms-swift kayıtlarını supervised fine-tuning (SFT) için hazırlar. Pretraining'den sonra kullanılmak üzere tasarlandı. Araçlar çalıştırılmaz. Betikler model indirmez ve veri göndermez.

## Hazırlık

Depo kökünden çalıştırın. Python 3.12, ana projenin bağımlılıkları ve C++17 derleyicisi gerekir. Girdi dizinindeki `train_*.jsonl` dosyalarının her satırında JSON dizgesi olarak `tools` ve liste olarak `messages` bulunmalıdır. İlk iki rol system ve user, son rol assistant olmalıdır. Her çağrı grubunun hemen ardından çağrı sırasıyla birer tool_response beklenir.

```sh
.venv/bin/python lm/sft/prepare.py data/source data/sft-2048 --limit 2048
.venv/bin/python lm/sft/check.py data/sft-2048
```

Her hazırlıkta yeni bir çıktı dizini seçin. Daha uzun context için örneğin `--limit 16384` kullanılabilir. Mevcut Örgü MoE yapılandırması 2.048 token destekler. Büyük sınırla veri hazırlamak modelin context kapasitesini değiştirmez.

- `clean-*.jsonl` tüm turları ve araç şemalarını ms-swift biçiminde saklar. Baştaki düşünme blokları çıkarılır. E-posta ve tanınan bazı gizli alanlar maskelenir. Ad, işletme bilgisi ve başka hassas veriler kalabilir. Özel verileri ve bunlarla eğitilmiş ağırlıkları özel tutun.
- `sft-<limit>-*.jsonl` her konuşmanın sığan en uzun tamamlanmış asistan turuna kadarki bölümünü içerir. Yarım JSON veya kesilmiş cevap eklenmez. Hiç hedef sığmazsa örnek yalnızca temiz dosyada kalır. Tekrarlanan token dizileri elenir.
- `report.json` kaynak ve sözlük özetlerini, örnek sayılarını, toplam ve hedef tokenları verir. `excluded.jsonl` biçim hataları için dosya, satır ve neden içerir.
- İlk kullanıcı isteği Unicode, harf büyüklüğü, boşluk ve sayı bakımından normalleştirilir. SHA-256 özeti aynı olan istekler birlikte yaklaşık %90 eğitim, %5 validation ve %5 test olarak ayrılır. Bu işlem anlamca benzer tüm istekleri veya ortak müşteri kayıtlarını tespit etmez. İki context sürümü birbiriyle örtüşür. Bunları birleştirmeyin.

## İleti biçimi ve loss

Her satırdaki `group` bölme anahtarı, `clean_line` ilgili temiz dosyanın 1 tabanlı satır numarasıdır. Modele yalnızca `input_ids` ve `labels` verilir. Etiketler kaydırılmamıştır. Örgü-88K v2 her metin parçasını ayrı ayrı kodlar. Aynı biçimi çıkarımda da kullanın.

1. BOS, ardından sistem metni ve kısa araç kataloğu tek satır JSON olarak gelir. 24 araca kadar isimler ve parametre adları bulunur. İsteğe bağlı parametreler soru işareti ile işaretlenir. Daha büyük kataloglarda araç adları son noktadan ayrılıp ad alanına göre gruplanır. Katalog seçiminde modelden beklenen cevap kullanılmaz. Tam açıklamalar ve türler temiz dosyadadır.
2. Kullanıcı ve araç sonuçları tek anahtarlı JSON satırlarıdır. Asistanın sırası düz metin `assistant\n` ile başlar.
3. Asistan tek bir JSON nesnesi üretir. Metin varsa `text`, çağrılar varsa `calls` bulunur. Her çağrı `name` ve `arguments` içerir. EOS turu bitirir. Birden fazla çağrının sonuçları kaynak sırasını korur.
4. Sistem, şema, kullanıcı ve araç sonuçları için etiketler -100'dür. Kaynakta `loss: false` taşıyan veya önizleme olmayan yazma çağrısı içeren grubun tüm çıktısı o turda maskelenir. Sadece seçilen asistan yanıtları ve EOS dil modelleme kaybına katılır. Yönlendirici dengeleme kaybı ayrıca hesaplanır.
5. Dönüştürücü araç adlarını ve üst düzey parametre anahtarlarını kontrol eder. Gerçek serviste tam şema, kullanıcı yetkisi, önizleme ve onay denetimi ayrıca uygulanmalıdır. Maskeleme bu denetimleri sağlamaz.

## Modelle kontrol

```sh
uv run --no-project --python 3.12 --with torch==2.8.0 --with transformers==4.57.3 --with pyahocorasick==2.3.1 lm/sft/moe.py data/sft-2048
```

[Model adaptörü](moe.py) tek örnekte yalnızca hedef tokenlardan önceki konumlar için sözlük skorlarını hesaplar. Küçük ağda standart masked loss ile eşitliği ve bir güncellemeyi denetler. `--full` seçeneği rastgele başlatılmış [tam MoE modeli](../plan_moe/README.md) üzerinde tek ileri geçiş yapar. Bu kontroller ağırlık kaydetmez. Ön eğitim ve SFT sonrasında araç adı doğruluğunu, parametre eşleşmesini, yanlış yazma girişimlerini ve son yanıtların araç sonuçlarıyla tutarlılığını ayrı ölçün.

## Yoğun model (Örgü-1B) ile SFT

[dense.py](dense.py), `export.py` çıktısı bir temel modelden başlayıp `sft-<limit>-*.jsonl` dosyalarıyla eğitir.
Loss yalnız assistant tokenlarında hesaplanır ve her adımda adımın tüm hedef tokenlarına bölünür; padding sonucu
değiştirmez. 2048'den uzun sınırlar için `--yarn 8` RoPE tablolarını YaRN ile genişletir ve dışa aktarılan
`config.json` dosyasına `rope_scaling` yazar. En iyi validation loss'taki model `OUT/best`, eğri `OUT/sft-log.json`
dosyasına gider. [test_dense.py](test_dense.py) maskelemeyi, padding bağımsızlığını, küçük bir ezberleme koşusunu
ve YaRN dışa aktarımını CPU'da sınar.

```sh
PYTHONPATH=.:lm/pretrain:lm/sft python lm/sft/dense.py data/sem-mcp/synthetic-v1 MODEL_DIR runs/sft-synth --limit 2048
```

Gerçek kayıtlardan hazırlanmış veriyle eğitilen ağırlıklar özel kalmalıdır (yukarıdaki notlara bakın).

### İlk deneme: sentetik veri (23 Aralık 2026)

Örgü-1B Base v0.1, `synthetic-v1` (1.152 örnek) ile 3 epoch, lr 2e-5, 108 step; yaklaşık 2 dakika.
Sonuçlar `results/orgu-1b-sft-synthetic.json` dosyasında. Ağırlıklar yalnız ağ diskinde, yayımlanmadı.

| Test (240 asistan turu, 96'sı çağrı) | Önce | Sonra |
|---|---:|---:|
| Birebir eşleşme | %0 | %79 |
| Geçerli JSON | %3 | %100 |
| Doğru tür (metin/çağrı) | %0 | %90 |
| Araç adı (çağrı turları) | %0 | %75 |
| Parametreler (çağrı turları) | %0 | %73 |

Hataların tamamına yakını tek bir kalıpta: model `sim.order` çağırması gereken yerde aracı çağırmadan sipariş
durumunu uyduruyor ("iptal edildi"). Bu, gerçek kullanımda en tehlikeli hata türüdür. Genel Türkçe BPB
1,2953'ten 1,3091'e kötüleşti (+%1,1); uzun mesafede kişi uyumu çiftleri 26/30'dan 11/30'a düştü. Küçük ve dar
veriyle 3 epoch fazla geliyor: sonraki denemede daha az epoch, genel metin karışımı ve araç çağırmadan cevap
vermeyi cezalandıran örnekler gerekir.

### İkinci deneme: genel metin karışımı

2 epoch, lr 2e-5, 72 adım; her adımda asistan hedefleri kadar BİLGEM pretraining metni (`work/{001,037,073,109}.bin`).

| Ölçü | Temel | 1. deneme | 2. deneme |
|---|---:|---:|---:|
| Birebir eşleşme | %0 | %79 | %65 |
| Araç adı (çağrı turları) | %0 | %75 | %100 |
| Parametreler (çağrı turları) | %0 | %73 | %85 |
| Genel BPB (makro) | 1,2953 | 1,3091 | 1,3412 |
| Uzun mesafede kişi uyumu (çift) | 26/30 | 11/30 | 8/30 |

Karışım sipariş çağrısını düzeltti ama metin cevaplarında araç sonucunda olmayan sayılar uyduruluyor ve genel
Türkçe daha çok bozuldu. Pretraining learning rate'i sıfıra inerek bitti; yeni bir AdamW ile 2e-5 genel metinde
bile modeli kaydırıyor. Sonraki deneme için learning rate (ör. 5e-6) ve epoch sayısı düşürülmeli.

### Üçüncü deneme: düşük learning rate

2 epoch, lr 5e-6, genel metin yok. Birebir eşleşme %59, araç adı %75, parametreler %68; genel BPB 1,3100,
uzun mesafede kişi uyumu 24/30 (temel 26/30). Düşük oran dil bilgisini büyük ölçüde korudu ama araç kullanımını
daha az öğretti. BPB'deki yaklaşık %1'lik artış üç denemede de var; learning rate'ten değil verinin
darlığından geliyor gibi görünüyor.

Metin cevabı hataları uydurmadan çok template karışması: "eldeki adet" sorusuna model serbest stok template'iyle
cevap veriyor ve çıkarmayı yanlış yapıyor (102 − 38 için "3 adet"). Test ifadeleri eğitimdekilerden farklı ve
eğitimde işlev başına yalnız 3 kalıp var. Asıl darboğaz veri çeşitliliği; sonraki adım sentetik üreticiye ifade
çeşitliliği ve hesap gerektiren cevaplarda doğru sayı örnekleri eklemek.

### Dördüncü deneme: çeşitlendirilmiş veri (synthetic-v2)

İşlev başına 16 eğitim kalıbı, 1. denemenin ayarları (3 epoch, lr 2e-5). Validation loss 0,037'den 0,022'ye indi.
Genel BPB 1,2924 — Base modelden (1,2953) bile iyi; uzun mesafede kişi uyumu 25/30 (temel 26/30). Yani
genel Türkçe gerilemesinin nedeni veri darlığıymış. Test: birebir %69, araç adı %78, parametreler %78, tür %81.

Kalan hata çoğunlukla "eldeki adet" sorusu: model "kullanılabilir stok" template'ini seçiyor ve çıkarmayı yanlış
yapıyor (73 − 66 için "2"). Soru gerçekten iki anlamlı; ama çıkarma hatası modelin aritmetik sınırı. Araç
tasarımında hesaplanan değerin (örneğin `available`) araç sonucunda verilmesi bu hatayı ortadan kaldırır.

### Beşinci deneme: araç hesaplanmış değeri döndürüyor (synthetic-v3)

v2'ye tek ek: `sim.inventory` sonucu `available` değerini de verir. Ayarlar 4. deneme ile aynı. Test: birebir
%88, araç adı ve parametreler %100, tür %90; validation loss 0,0099. Genel BPB 1,2976 (temel 1,2953),
uzun mesafede kişi uyumu 22/30. Sayı hataları tamamen kalktı: model artık çıkarma yapmıyor, sayıyı kopyalıyor.

Kalan tür hatalarının tamamı tek test kalıbı: "{kod} stok ayırma sonucunu tahmini olarak göster." Beklenen
cevap miktarı sormak; model önce stoğa bakıyor. Bu kalıp eğitimdeki eksik-miktar ifadelerinden uzak ve
tartışmalı bir durum. Sonuç: küçük modelde araç tasarımı (hesaplanmış alanlar) ve ifade çeşitliliği, eğitim
ayarlarından çok daha belirleyici.

## Gerçek veriyle SFT planı (sem-mcp)

Sentetik denemeler üç ders verdi: (1) genel Türkçeyi koruyan şey learning rate'ten çok veri çeşitliliği;
(2) 1B model aritmetikte güvenilmez, hesaplanmış değerler araç sonucunda gelmeli; (3) lr 2e-5 ve loss'un
asistan tokenlarıyla sınırlanması yeterli. Gerçek verinin toplam görünümü (`final-16384`, yalnız eğitim):

| Ölçü | Değer |
|---|---:|
| Konuşma | 9.428 (8.927 farklı ilk istek; çeşitlilik sorunu yok) |
| Çağrılan araç | 68; en sık 10 araç çağrıların %79'u, 17 araçta 20'den az çağrı |
| Konuşma başına çağrı | medyan 3, %90'lık dilim 5 |
| Araç sonucu uzunluğu | medyan 1,3 bin, %90'lık dilim 11 bin, %99'luk dilim 34 bin karakter |
| Tam sığan konuşma | 2048'de %11, 16384'te %84 |
| Token / hedef token | 2048: 14,1 M / 0,65 M · 16384: 76,1 M / 2,64 M |

Araç sonuçları uzun olduğu için asıl eğitim 16384 context'te olmalı; 2048 sürümü çoğu konuşmada yalnız ilk
çağrıyı öğretir. Bu, ayrı bir 16k/YaRN ön eğitimi yerine SFT'nin kendisini uzun context uyarlaması yapar.

1. **Gizlilik kararı (kullanıcı):** veri ve ağırlıklar RunPod ağ diskine çıkar mı? Çıkmazsa eğitim yerel
   GPU gerektirir. Ağırlıklar her durumda özel kalır, yayımlanmaz.
2. **Ölçüm hazırlığı (yerel, ücretsiz):** `score.py` artık KV önbelleğiyle üretiyor (önek bir kez işlenir;
   `test_score.py` önbellekli ve tam hesaplı çıktının eşitliğini sınar). Ölçüye "yazma girişimi" (önizlemesiz yazma çağrısı) ve "sonuçta olmayan
   sayı" eklenmeli. Test 532 konuşma, 1.954 tur; 68 aracın seyrek olanları ayrıca raporlanmalı.
3. **Kısa hız ölçümü — yapıldı (23 Aralık, ~0,45 USD):** 16384 context, YaRN 8, 8 adım: saniyede
   ~17.500 token, bellek yetti; train loss 2,17'den 1,97'ye indi. KV önbellekli puanlama 5. denemenin sonucunu
   birebir yeniden üretti (GPU, bf16). Eski plan metni: `--limit 16384 --yarn 8` ile 20 adım; bellek, token/saniye ve validation
   loss'un ilk eğimi. Bellek yetmezse etkinlik yeniden hesaplama (activation checkpointing) eklenir.
4. **Ana eğitim:** 2 epoch, lr 2e-5, YaRN 8, `budget` 16384. Süre ve maliyet 3. adımın hızından hesaplanır;
   ölçülen hızla 76 M token/epoch yaklaşık 72 dakika; 2 epoch, ara
   validation'lar ve 200 test konuşmasının puanlanmasıyla toplam yaklaşık 3,5 saat, 7–8 USD.
5. **Değerlendirme:** test puanı, genel BPB, uzun mesafede kişi uyumu ve 4–12k uzun context loss'u
   (`eval_long.py`); Base modelin zero-shot YaRN 8 sonuçlarıyla karşılaştırma.
6. **Araç tarafı önerisi (sem-mcp):** model çıkarma/toplama yapmasın diye sonuçlara hesaplanmış alanlar
   (kullanılabilir miktar, toplam tutar gibi) eklenmesi; çok uzun sonuçların özetlenmesi context'i de kısaltır.

## OpenAI uyumlu sohbet API'si (LangChain)

[chat.py](chat.py) OpenAI `messages` + `tools` isteğini eğitimdeki chat template'e birebir çevirir (BOS, sistem ve kısa
katalog satırı, `{"user"}`/`{"tool_response"}` satırları, `assistant\n`, JSON cevap, EOS) ve modelin
`{"text"|"calls"}` çıktısını OpenAI `tool_calls` iletisine dönüştürür. Biçime uymayan çıktı çağrıya
çevrilmez, metin olarak döner. Sentetik v3'ün 1.440 kaydının tamamında ve gerçek test kümesinin 532 kaydında
üretilen tokenlar eğitim satırlarıyla aynıdır ([test_chat.py](test_chat.py) bunu gizli veri olmadan sınar).

[serve_chat.py](serve_chat.py) `/v1/chat/completions` ve `/v1/models` sunar; vLLM (GPU) veya `ORGU_BACKEND=torch`
(KV cache'li greedy decoding, GPU'suz) ile çalışır. Varsayılan `temperature` 0'dır; yalnız `tool_choice: auto`
desteklenir; akış istenirse cevap tek parça gönderilir.

```sh
ORGU_MODEL=runs/sft/out/best PYTHONPATH=.:lm/pretrain:lm/sft python lm/sft/serve_chat.py
```

```python
from langchain_openai import ChatOpenAI
llm = ChatOpenAI(base_url="http://127.0.0.1:8000/v1", api_key="local", model="orgu-1b-sft", temperature=0)
agent_llm = llm.bind_tools(tools)
```

Model aracı yalnız önerir; çalıştıran istemcidir. Yetki, önizleme ve onay denetimleri ajan tarafında kalmalıdır.
Katalog yalnız araç ve parametre adlarını içerir: model eğitimde görmediği araçları açıklamasından öğrenemez.

## Verilen her aracı kullanmayı öğretmek (template v2)

Ajan modele hangi MCP araçlarını verirse onları kullanmalı; araç listesini ezberlemek yetmez. Ölçüm
(gerçek verinin 300 eğitim örneği): konuşma başına medyan 26, en çok 114 araç; yalnız adlarla katalog medyan
590 token, açıklama ve türlerle 2.600, en çok 11.600 token.

[prepare_general.py](prepare_general.py) `clean-*.jsonl` dosyalarından şunu üretir:

- Katalog v2: araç başına ilk cümleden en çok 120 karakterlik açıklama, parametre türleri, isteğe bağlılar `?`.
- Konuşmanın çağırdığı araçlar artı rastgele çeldiriciler, toplam 8–24 araç, karışık sırada.
- Eğitimde konuşmaların %30'unda ad alanları tutarlı biçimde değiştirilir (katalog ve çağrılar birlikte).
- Orta sıklıktaki 8 araç train ve validation setinden tamamen çıkarılır; bunları çağıran test konuşmaları `unseen`
  olarak işaretlenir ve `score.py` bunları ayrıca raporlar.

Sonuç (16384): eğitim 8.734 örnek, 74,5 M token, 2,29 M hedef token (694 konuşma ayrılan araçlar için
çıkarıldı); validation 481; test 532, bunların 29'u görülmemiş araç kullanır. `chat.py`/`serve_chat.py`
varsayılan olarak v2 template'ini kurar (`ORGU_TEMPLATE=2`); test kümesinin tamamında ve 300 eğitim örneğinde
üretilen tokenlar eğitim satırlarıyla aynıdır.

## Instruct denemesi (genel Türkçe sohbet)

[prepare_instruct.py](prepare_instruct.py) Aya veri kümesinin Türkçe satırlarını (insan yazımı) ve
`merve/turkish_instructions` kümesini (Alpaca tarzı çeviri) temizler, tekrarları atar ve araçsız sohbet
template'ine (v2) çevirir: 52.599 eğitim satırı, 5,15 M token. 2 epoch, lr 2e-5, 16 dakika (~1 USD).
[compare.py](compare.py) 20 sabit soruya temel ve instruct modelin cevaplarını yan yana üretir
(`results/orgu-1b-instruct.json`).

| Ölçü | Temel | Instruct |
|---|---:|---:|
| Test loss (cevap tokenları) | 3,161 | 2,477 |
| Genel BPB (makro) | 1,2953 | 1,3906 |
| Uzun mesafede kişi uyumu | 26/30 | 16/30 |

Base model template'i sürdürüp aynı satırları tekrarlıyor; instruct model 20 sorunun hepsinde cevabı bitiriyor,
akıcı Türkçe yazıyor (Ankara, gezegen sırası, kod incelemesi, stok sayımı doğru). Hatalar: basit hesap
(12/4 için 5), özetlemede metni aynen kopyalama, liste tekrarı, kimlik sorusuna uydurma, rol karışıklığı
(e-postada müşteriye soru sorma). Genel BPB %7 kötüleşti: Alpaca çevirisinin dar ve yapay üslubu modeli
kaydırıyor. Sonraki adım: çevirinin payını azaltmak, sentetik denemelerdeki gibi genel metin ve çeşitli
kaynaklarla karıştırmak, daha az epoch.

### İkinci instruct denemesi: daha az çeviri

Aya'nın tamamı ve merve satırlarının %30'u (18.312 satır, 1,81 M token), 1 epoch, lr 1e-5. B varyantı ayrıca hedef
tokenların yarısı kadar BİLGEM pretraining metni karıştırır. Test ve validation ilk denemeyle aynıdır.

| Ölçü | Temel | v1 | A | B |
|---|---:|---:|---:|---:|
| Test loss | 3,161 | 2,477 | 2,576 | 2,588 |
| Genel BPB (makro) | 1,2953 | 1,3906 | 1,2984 | **1,2936** |
| Uzun mesafede kişi uyumu | 26/30 | 16/30 | 22/30 | 22/30 |

Genel Türkçe gerilemesi kalktı: B temel modelden bile biraz iyi. Test loss v1'den yüksek (daha az uyum), cevap
kalitesi benzer: B özetlemeyi ilk kez gerçekten yaptı, iklim listesi tekrarsız, çocuk ve doğum günü cevapları
daha yerinde; ama gezegenleri "A, B, C…" diye saydı, kendini tanıtırken "[Adınız]" tekrarına düştü, Python
cevabı bozuk, 12/4 için yine 5 dedi. A'nın Python cevabında template JSON'u sızdı. Yayın adayı: B.

Yayın: B varyantı [aydinozturk/Orgu-1B-Instruct-v0.1](https://huggingface.co/aydinozturk/Orgu-1B-Instruct-v0.1)
olarak yayımlandı. Kart `results/model-cards/Orgu-1B-Instruct-v0.1.md`, depodaki bağımsız sohbet betiği
`results/model-cards/Orgu-1B-Instruct-v0.1-chat.py` (eğitim satırlarıyla 31/31 aynı token dizisi).

## Gerçek veriyle 16k araç eğitimi (ilk koşu)

Instruct v0.1 (B) üzerine `general-16384` (gerçek sem-mcp konuşmaları, template v2, 8 araç tamamen dışarıda),
16384 context, YaRN 8, 2 epoch, lr 2e-5, 546 step, genel metin oranı 0,5. ~21.700 token/sn, eğitim
~2,1 saat, toplam ~8,9 USD. Ağırlıklar özel, yalnız ağ diskinde. Sonuçlar `results/orgu-1b-sft-real16k.json`.

| Ölçü | Değer |
|---|---:|
| Validation loss | 2,664 → 0,490 |
| Genel BPB (makro) | 1,2991 (temel 1,2953) |
| Test, ilk 150 konuşma (369 çağrı turu): çağrı/metin kararı | %88 |
| … doğru araç adı | %85 |
| … doğru argümanlar | %56 |
| … tam eşleşme | %37 |
| Hiç görülmemiş 8 araç (29 konuşma): araç adı / argüman / tam | %52 / %27 / %21 |

Model ne zaman araç çağıracağını ve hangi aracı seçeceğini büyük ölçüde öğrendi; argümanlar zayıf. Yeni
araçlara genelleme sınırlı. Sonraki adımlar: argüman hatalarının türlerine bakmak (eksik alan, yanlış değer,
biçim), çok alanlı sentetik araçlarla çeşitlilik, uzun context loss'unu ölçmek (`eval_long.py` pod'da
`transformers` ister).

Argüman değerlerinin kaynağı (test, ilk 150 konuşma, 758 değer): önceki araç sonucundan kopyalanacak
%32, iç içe nesne/liste %18, kullanıcı mesajında aynen geçen %18, küçük sayı %15, context'te aynen geçmeyen
(çıkarım: tarih, kod, normalleştirme) %12, true/false/null %4. En büyük pay uzun araç sonuçlarından değer
kopyalamak; argüman hatalarının bununla ilişkisi `score.json` içindeki kaçırılan örneklerle doğrulanmalı.
(Not: eğitim satırlarında araç sonucu, önceki cevabın EOS'undan hemen sonra aynı satırda başlar.)

Gerçek hata türleri (`arg_errors.py`, test ilk 60 konuşma, 160 çağrı turu; değer kaynağına göre doğru oranı):

| Beklenen değerin kaynağı | Doğru | Yanlış / eksik |
|---|---:|---:|
| Araç sonucundan kopyalama | 104 (%91) | 10 (9'u sonuçtaki başka bir değer) |
| Araç kataloğu (enum) | 24 (%100) | 0 |
| Context'te geçmeyen (çıkarım) | 10 (%83) | 2 |
| Küçük sayı | 31 (%74) | 11 |
| İç içe nesne/liste (filtre) | 45 (%58) | 33 |
| Kullanıcı mesajındaki değer | 19 (%58) | 14 |

Uzun sonuçlardan kopyalama tahmin edildiği gibi zayıf değil, iyi çalışıyor. Asıl hatalar kullanıcının
söylediğini argümana çevirmekte (Türkçe ekli biçimden yalın değere, büyük/küçük harf, eş anlam) ve iç içe filtre
nesnelerinde. Görülmemiş araçlarda (117 çağrı turu) yanlış araç adı/sayısı %26, çözülemeyen JSON %21:
katalogdaki kısa açıklamadan yeni aracı doğru kullanmak zor. Önerilen düzeltmeler: kullanıcı ifadesinden
argüman çıkaran ve filtre nesnesi kuran sentetik örnekler (gerçek araç şemalarıyla), daha çok araç çeşidi ve
görülmemiş araç örnekleri; uzun context ölçümü için pod'da `transformers` + uyumlu `tokenizers`.
