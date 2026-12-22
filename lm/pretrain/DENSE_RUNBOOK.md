# Örgü-88K v2 · 1,08B yoğun kontrol

Bu akışta web önizlemesi, tam BİLGEM ile oluşturulan eğitim dizini ve GPU denemesinin çıktısı ayrı tutulur. Hazırlık komutları GPU gerektirmez. Kaynak dosyalarının ve yerel test metinlerinin bulunduğu proje kökünden çalıştırın. Örneklerde dizinler yeni olmalıdır. Aynı sonucu yeniden üretmek için farklı bir çıktı dizini kullanın.

## 1. Sabit kaynaklar ve akış

[Kaynak kilidi](../blend/sources-v1.json) her açık dosyanın yolu, depo ve sürüm kimliği, bayt sayısı ve SHA-256 değerini içerir. Kilitte 145 BİLGEM ve 611 web parçası var. Lisanslar veri kartlarından gelir. Her kaynak için kullanım ve atıf kapsamını dağıtımdan önce inceleyin. Python 3.12, NumPy, PyArrow, pyahocorasick, requests, huggingface-hub ve bir C++17 derleyicisi kullanılır. Denemede kullanılan yerel sürümler üretim raporunda bulunur.

```bash
.venv/bin/python lm/blend/public_sources.py
.venv/bin/python lm/pretrain/preflight.py web data/blend/web-v1
.venv/bin/python lm/pretrain/make_mix.py data/ready/example-29m --counts 1 1 1
.venv/bin/python lm/pretrain/verify_selection.py data/ready/example-29m --pin "$(cat data/ready/example-29m/mix.sha256)"
```

İlk üç parça [web-v1 talimatlarıyla](../blend/README.md) bir defa hazırlanır. Bu adımda sürümü sabit pilot dosyaları, ortak testler, 4.000 BİLGEM kesiti ve hariç tutma izleri kullanılır. İlk dosyayı ikinci kez saymayın. Yeni parçaların her biri sırayla, 512 satırlık gruplarda ve sabit Parquet sırasıyla işlenir. İlk örnekte site başına 40.000 token sınırı üç kaynak için ortaktır. Devamında bu sınır parça başınadır. Yakın kopya denetimi aynı parçadaki belgelerle sınırlıdır. Tüm seçimin tam belge tekrarları daha sonra birlikte ayıklanır.

Aşağıdaki komutlar yalnız açık veri indirir. `--download` ham dosyaları yerel önbellekte bırakır. `--stream` eksikleri geçici alana indirir, SHA-256 kontrolünden sonra işler ve yalnız kendi geçici kopyasını kaldırır. Var olan ham dosyalara dokunmaz. Bu iki bayrak olmadan eksik dosya varsa durur. `--only Cosmos`, `--only Mogan` veya `--only FineWeb2-HQ` ile kaynak seçilebilir. `--first` ilk örnek dahil kaynak başına parça sayısıdır. Tekrar çalıştırma tamamlanmış, doğru özetli çıktıları atlar.

```bash
.venv/bin/python lm/blend/extend_web.py --first 4 --stream
.venv/bin/python lm/pretrain/make_mix.py data/ready/example-444 --counts 4 4 4
.venv/bin/python lm/pretrain/verify_selection.py data/ready/example-444 --pin "$(cat data/ready/example-444/mix.sha256)"
```

Tüm web adaylarını işleme komutu ` .venv/bin/python lm/blend/extend_web.py --first 392 --stream` şeklindedir. Yaklaşık 157,83 GB ham veri içerir, önbellek isabeti aktarımı azaltır. İndirme süresi ve temiz token miktarı önceden garanti edilemez. Önbellek ve dosya sayısına göre boş alanı izleyin.

## 2. BİLGEM birimi erişilebilir olduğunda

CPU ya da GPU kiralamadan önce, mevcut BİLGEM paketini salt okunur biçimde erişilebilir kılın. Yerel karşılaştırma betiği çok sayıda okuma yapar. Uzak dosya sisteminde aynı dosyalar tekrar tekrar ağdan okunuyorsa önce yetkili yerel salt okunur kopya kullanın. Aşağıdaki değişken doğrudan `packed.json`, `000.bin`–`144.bin` ve `000.val`–`144.val` içeren dizini belirtir. Yerel sabit test dosyaları kendi yerlerinde kalır.

```bash
export ORGU_BILGE=/mounted/orgu-bilge-prep/data/orgu-v2/work
.venv/bin/python lm/pretrain/make_mix.py data/ready/dense-v1 --counts 4 4 4 --bilge "$ORGU_BILGE"
export ORGU_MIX=data/ready/dense-v1
export ORGU_MIX_SHA256="$(cat "$ORGU_MIX/mix.sha256")"
.venv/bin/python lm/pretrain/verify_selection.py "$ORGU_MIX" --pin "$ORGU_MIX_SHA256" --bilge "$ORGU_BILGE"
```

İlk aşamada 145+145 parçanın boyutu, kimlikleri, BOS/EOS dizisi, kaynak belge toplamı, parça sınırları, sabit örnekleri ve özetleri `bilge-audit.json` içine yazılır. Bilinen güvenilir eski bir dosya özeti listesi varsa karşılaştırın. Önceki toplam token sayısı tek başına parça içeriğini doğrulamaz. Sonraki çalıştırmalar için dizin ve manifest özetini ayrı saklayın.

BİLGEM'in tam .val dizisi, yereldeki yedi pilot .val, ortak testler, BİLGEM kesitleri ve 288 kısa karşıtlık cümlesi korumaya alınır. Hızlı tarama 32 tokenlık pencere ve tam belge için 64 bit özet kullanır. Çakışma varsa fazladan blok elenebilir. Kısa karşıtlıklarda doğrudan token eşleşmesi aranır. Önce BİLGEM, ardından Cosmos, Mogan ve FineWeb2-HQ sırasıyla ilk belge tutulur. Sonraki tam kopyaya veya test eşleşmesine değen tüm 2.049 tokenlık pencereler çıkarılır. Bu denetim yeniden yazılmış cümleleri garanti etmez. Kısa belgeler için tam BİLGEM .val belgeleri de tekrar kümesine eklenir. İkinci geçiş yalnız seçilmiş eğitim pencerelerini dosyadan okur. Beklenen sonuç `bilge_checked=true` ve `matches=0`.

Eğitim verisi ikinci kez kopyalanmaz. Her blokta dosya numarası ve dosya içi blok numarası iki küçük uçlu uint32 olarak `blocks.u32` içine yazılır. Dosya sonlarında eksik bloklar ve son eksik optimizer adımı alınmaz. Dizinin her parçası `mix.json` ile sabitlenir. Eğitim sıralaması 73, doğrulama 81, son adımı tamamlama seçimi 77 tohumudur. Ana doğrulama 128 × 2.048 hedef olarak sabittir.

`--target` açıkça istendiğinde 9 milyar BİLGEM ve 8 milyar doğal web hedefine yetecek benzersiz blok gerekir. Önce üç web kaynağı arasında dengeli dağıtım denenir. Küçük kaynağın kalan kotası diğerlerine paylaştırılır. Yeterli blok yoksa komut hata verir. Hedef seçimi ve adımlar tam bloklara aşağı yuvarlanır. Bu komut için tüm kaynakların hazırlanmış olması gerekir.

```bash
.venv/bin/python lm/pretrain/make_mix.py data/ready/dense-target-v1 --counts 114 392 105 --bilge "$ORGU_BILGE" --target
```

Kalan 8 milyar kitap, akademik metin, İngilizce, kod ve matematik bu karışıma dahil edilmedi. Gerçek üretim manifestini inceledikten sonra bağımsız bir konumda SHA-256 değerini sabitleyin. Yalnız web önizlemesiyle eğitim reddedilir.

## 3. Yerel kontroller

```bash
.venv/bin/python -m unittest discover -s lm/blend
.venv/bin/python lm/pretrain/test_preflight.py
.venv/bin/python lm/pretrain/test_mix.py
.venv/bin/python lm/pretrain/test_watch.py
.venv/bin/python lm/sft/test_prepare.py
PYTHONPATH=.:lm/pretrain uv run --offline --no-project --python 3.12 --with torch==2.8.0 --with transformers==4.57.3 --with pyahocorasick==2.3.1 python lm/pretrain/check_resume.py "$ORGU_MIX" data/ready --pin "$ORGU_MIX_SHA256"
```

CPU testi iki adım ve sonraki adımın tekrarını küçük modelle yapar. Sonraki kayıp, gradyan normu ve örnek ağırlıklar aynı olmalı. Tam eğitim dizininde doğrulama kaybını da denetler. CPU sonucu CUDA onayı için kullanılamaz.

## 4. Gelecekteki H100 kontrolü

İlk koşu yalnız kontrol içindir. GPU açılmadan hazırlık, veri ve kod yükleme, boş alan kontrolü, hesap bakiyesi, fiyat ve kapatma mekanizması hazır olmalı. Kullanılacak imajda PyTorch CUDA, Liger Kernel, safetensors ve NumPy önceden bulunmalı. İmajın özetini ve bağımlılık sürümlerini kaydedin. En az 35 GB geçici boş alan ve esas eğitim öncesi 43,3 GB kayıt payına ek olarak 20 GB güvenlik payı ayırın.

Sadece yeni bir tek H100 NVL için, US-KS-2 konumunda en çok 3,19 USD/saat ve oluşturma zamanından en geç 30 dakika sonra [RunPod v2 stopAt](https://docs.runpod.io/api-reference-v2/pods/create-a-pod) koşuluyla ilerlenebilir. Kuyruk ve otomatik yeniden başlatma kapalı olmalı. 30 dakikalık GPU maliyeti en fazla 1,595 USD. Bağımsız durdurma sınırı sağlayıcı tarafından ayarlanmış olmalı. Faturalamanın gerçekten kesildiği sonradan doğrulanır.

Dış makinede yalnız yeni oluşturma yanıtının `id`, `name`, `createdAt` alanlarını özel bir dosyaya alın. Ad `orgu-dense-check-` ve 16 rastgele küçük onaltılık karakterden oluşmalı. API anahtarı dış yönetici ortamında kalır. SSH yapılandırmasında doğrulanmış yeni pod adresi ve ana makine anahtarı kullanılmalı. Eğitim podu erişim anahtarı içermemeli. Örnek komuttaki SHA-256 değerini önceden doğrulanmış değer ile değiştirin. Yeni oluşturma zamanı üzerinden ilk 5 dakikada başlatılır. Koşu dizini ve ortam değişkenleri aşağıda somutlaştırılmıştır.

```bash
.venv/bin/python lm/pretrain/watch.py --live /private/new-pod.json ssh -o BatchMode=yes -o ConnectTimeout=10 -o StrictHostKeyChecking=yes orgu-new-smoke 'cd /workspace/orgu-bilge-prep && ORGU_MIX=data/ready/dense-v1 ORGU_MIX_SHA256=VERIFIED_SHA256 ORGU_BILGE=data/orgu-v2/work ORGU_SCRATCH=/workspace/orgu-bilge-prep ORGU_SMOKE_RECEIPT=data/ready/smoke-v1.json bash lm/pretrain/smoke_dense.sh'
```

Denetleyici pod oluşturamaz, silemez ve başlatamaz. [Kimlik, fiyat ve durum](https://docs.runpod.io/api-reference-v2/pods/get-a-pod) kontrolünden sonra ön plandaki SSH sürecini izler. Başarı, hata, 120 saniye çıktı gelmemesi, kontrol kesintisi veya 25. dakika durumunda yalnız eşleşen pod için [stop eylemi](https://docs.runpod.io/api-reference-v2/pods/trigger-a-pod-state-transition) ister. Durumu tekrar okur, EXITED teyidi alamazsa uyarıyla başarısız olur. Yerel bilgisayar kapanırsa sağlayıcıdaki stopAt ikinci korumadır. Bir API sorunu veya sağlayıcı hatası durumunda faturanın kesin kesileceği garanti edilemez. Ücret sınırını sağlayıcı ayarlarında ayrıca doğrulayın.

GPU denemesi gerçek yoğun yapılandırmayla nedensel kayıp, 10 tam adım, yazma, yeniden yükleme, sonraki adım karşılaştırması ve doğrulama mini grubunu sınar. Eğitim hedeflerine eklenmez. Geçici kayıt silinir. Çıktı JSON belgesi başarı halinde yazılır. Ana eğitim betiği sabitlenmiş karışım kullanıldığında bunu `ORGU_SMOKE_RECEIPT` üzerinden zorunlu tutar. Aynı veri özeti, kod özeti, donanım, PyTorch ve CUDA sürümleri aranır. Bu dosya yerel tutarlılık kontrolüdür. Erişim yetkisi veya maliyet onayı sağlamaz. Deneme sonrasında yeni fiyat, gerçek hız, ayrılan token sayısı ve bağımsız ana koşu zaman sınırı hesaplanmadan ana eğitime geçilmez. 30 dakikalık denetleyici yalnız kısa denemeye ayrılmıştır.
