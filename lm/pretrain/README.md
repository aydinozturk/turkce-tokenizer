# Örgü-88K v2 ile ön eğitim

[1,08B yoğun model için sürümlü veri hazırlığı, doğrulama ve GPU deneme adımları](DENSE_RUNBOOK.md)

[1B–3B deneyleri](#1b3b-deneyleri) için boyut, token hedefi ve hız testi aşağıda. Yayımlanmış 405M modelinin ayarları korunuyor.

## Örgü-405M Base

Örgü-405M, Örgü-88K v2 ile sıfırdan eğitilen bir Türkçe metin tamamlama modelidir. 405.387.520 parametreli bu sürümde instruction tuning veya tool calling eğitimi yapılmadı.

| Parameter | Value |
|---|---|
| Parameters | 405,387,520 |
| Architecture | `LlamaForCausalLM` · GQA · RoPE · RMSNorm · SwiGLU |
| Tokenizer | Örgü-88K v2 |
| `num_hidden_layers` | `18` |
| `hidden_size` | `1280` |
| `intermediate_size` | `3168` |
| `num_attention_heads` | `20` |
| `num_key_value_heads` | `5` |
| `max_position_embeddings` | `2048` |
| `vocab_size` | `88000` |
| `tie_word_embeddings` | `true` |
| `bos_token_id` | `87997` |
| `eos_token_id` | `87998` |
| `pad_token_id` | `87999` |

## Yerel kullanım

Ağırlıklar ve veriler Git dışında tutulur. Safetensors ve config.json dosyaları data/orgu405/base içinde olmalıdır. Apple Silicon için proje kökünde çalıştırın.

```sh
.venv/bin/python lm/pretrain/local.py "Türkiye'nin başkenti" --tokens 40
```

Standart Llama mimarisini okuyabilen Transformers ile ağırlıkları yükleyebilirsiniz. Metin ve kimlik dönüşümleri için bu depodaki orgu.Orgu88V2 kullanılır. Özel token ID’leri yukarıdaki tabloda verilmiştir.

```sh
uv run --no-project --python 3.12 --with torch==2.8.0 --with transformers==4.57.3 --with pyahocorasick==2.3.1 lm/pretrain/verify_hf.py
```

## CUDA eğitimi

Linux, g++, Python 3.12, PyTorch 2.15.0+cu132, liger-kernel 0.8.6, safetensors 0.8.0 ve Örgü bağımlılıkları kullanıldı. Komutları depo kökünde çalıştırın. Kaynak dosyaların bütünlüğü ile eğitim ve doğrulama ayrımı v2 betiklerinden gelir. Önce [v2 eğitim yönergelerine](../../v2/README.md) göre exclude.txt oluşturun. Var olan verileri yeniden hazırlamak için eşzamanlı çalışan iş olmadığını kontrol edin. Paketlenmiş veriler bellek eşlemeli dosyalardan okunur.

```sh
export PYTHONPATH=.:v2:deps
date +%s > start
python v2/download.py
python v2/prepare.py
python lm/pretrain/pack.py
python lm/pretrain/check.py
python lm/pretrain/bench.py
# Süre ve fiyatı kendi koşunuza göre belirleyin.
export END_EPOCH=$(date -d '+8 hours' +%s)
export GPU_PRICE="${GPU_PRICE:?Saatlik USD ücretini ayarlayın}"
export GPU_BUDGET=100
bash lm/pretrain/run.sh
```

Tüm 145 tarama çıktısı eksiksiz yazılmışsa, maske oluşturma aşamasında kesilmiş bir hazırlık için resume_masks.py kullanılabilir. Bu betik yalnızca eşleşen BİLGEM sürümleri, belge sayıları ve filtreler için tasarlandı.

## Pretraining

`pack.py` her dosyadan bir metni hem C++ hem Python tokenizer ile işler, token ID’lerini karşılaştırır ve toplam bayt sayısını kontrol eder. Her belge BOS ile başlar ve EOS ile biter. Eğitim kodu 2048 tokenlık blokları tüm kaynaklarda birlikte karıştırır (`seed=73`). Son eksik batch kullanılmaz.

| Parameter | Value |
|---|---|
| Optimizer | AdamW |
| Precision | BF16 |
| Micro batch size | 8 |
| Gradient accumulation steps | 8 |
| Tokens per optimizer step | 131,072 |
| Warmup steps | 300 |
| Peak learning rate | `4e-4` |
| Final learning rate | `4e-5` |

Warmup sonrasında learning rate sabit kalır. Planlanan sürenin son %65’inde cosine decay uygulanır. Bu aşama geçen süreye bağlı olduğu için kesintiler ve işlem hızı aynı step’teki learning rate değerini değiştirebilir. Validation loss, 128 sabit blokta nats/token cinsinden ölçülür.

## Checkpoint ve resume

Süre veya tahmini bütçe sınırında eğitim checkpoint kaydedip sonlanır. Kiralık sunucu açık kalır ve ücret işlemeye devam edebilir. `latest.pt` ve `previous.pt` dosyalarında model weights, optimizer state, step ve veri bilgileri bulunur. Süre dolmadan kesilen eğitimi aynı ayarlarla sürdürmek için `run.sh` komutunu tekrar çalıştırın. Süre dolduktan sonra ek eğitim için yeni bir learning rate schedule belirleyin. `model.safetensors` dosyası optimizer state içermez.

## 1B–3B deneyleri

[Profiller](profiles.py) Örgü-88K v2, context 2048 token, 64 boyutlu attention head'ler ve paylaşılan (tied) input/output embedding kullanır. Hepsi sıfırdan eğitilecek yoğun dil modelleridir. Tablodaki sayılar toplam parametre sayısını gösterir. Yeni boyutlar için eğitim sonucu yoktur.

| ORGU_SIZE | Parameters | Layers | Hidden / intermediate size | Q / KV heads | Micro-batch × gradient accumulation | Peak learning rate |
|---|---:|---:|---:|---:|---:|---:|
| 405m | 405.387.520 | 18 | 1.280 / 3.168 | 20 / 5 | 8 × 8 | 4e-4 |
| 1b | 1.082.083.328 | 20 | 2.048 / 5.632 | 32 / 8 | 4 × 16 | 3e-4 |
| 1.5b | 1.530.906.624 | 28 | 2.048 / 6.144 | 32 / 8 | 4 × 16 | 3e-4 |
| 3b | 2.945.946.624 | 27 | 3.072 / 8.192 | 48 / 12 | 2 × 32 | 2e-4 |

**Boyut seçimi.** Önceki paketlemede BİLGEM'in dört kaynağı 9.138.586.365 token üretti. Tek geçişte 1b için parametre başına 8,45, 3b için 3,10 token düşüyor. [Temiz metin baytlarının](../../results/orgu88-v2-data.json) %98,68'i sentetik kaynaklardan geliyor. Sabit süreyle ilk deneme için 1b'yi seçip doğal Türkçe metinlerdeki loss'u ayrıca izleyin. İlk karşılaştırmada 405M ile aynı AdamW ayarlarını ve veri sırasını koruyup boyuta göre yukarıdaki learning rate'leri deneyin.

### Kontrol ve süre hesabı

Aşağıdaki CPU testi tüm boyutların parametre sayısını bellekte ağırlık oluşturmadan denetler. Küçük bir modelde tek step'i, causal LM loss'unu, Örgü kimliklerini ve BF16 dışa aktarımdan sonra Transformers tahminlerini kontrol eder.

```sh
PYTHONPATH=. uv run --no-project --python 3.12 --with torch==2.8.0 --with transformers==4.57.3 --with pyahocorasick==2.3.1 lm/pretrain/check_profiles.py
```

CUDA ortamında veri indirmeden önce gerçek kartın hızını ölçün. Bu komutlar ağırlık kaydetmez. Süreyi, kart erişiminin başladığı andan itibaren hesaplayın. Örnek, 72 saatin son bir saatini dosya aktarımına ayırır.

```sh
export ORGU_SIZE=1b
export END_EPOCH=$(( $(date +%s) + 71 * 3600 ))
export PYTHONPATH=.:v2:deps
python lm/pretrain/check.py
python lm/pretrain/bench.py --hours 64
```

Hız testi rastgele tokenlarla iki warmup ve beş ölçüm adımı çalıştırır. Veri hazırlama, doğrulama ve kayıt süresini ayırdıktan sonra 64 net saat kalırsa 5 milyar token için yaklaşık 21.701 token/sn, tek geçiş için 39.664 token/sn gerekir. Hedefi ölçülen hıza ve kalan süreye göre belirleyin. Bellek ve hız ölçümlerini gerçek veride ilk 100 adımda kontrol edin.

### Eğitim ve değerlendirme

Yukarıdaki [CUDA eğitimi](#cuda-eğitimi) bölümünde anlatılan veri hazırlığını `pack.py` dahil tamamlayın. Aynı terminalde, saatlik ücret ödenmeyen bir GPU için örnek komutlar aşağıda. Kiralık kartta başlangıç zamanını `start` dosyasına kaydedin ve gerçek fiyatla bütçeyi girin.

```sh
export GPU_PRICE=0
export TARGET_TOKENS=5000000000
bash lm/pretrain/run.sh
```

Her adım 131.072 hedef token işler. Örnek hedef aşağı yuvarlanarak 38.146 adımda 4.999.872.512 token olur. Yeni boyutlarda hedef verilmezse bir tam geçiş planlanır. İlk 300 adımda veya kısa koşularda ilk %10 içinde learning rate artar (warmup). Son %65 boyunca cosine eğrisiyle tepe değerin %10'una düşer. Süre sınırı kaydedip durmak için kullanılır. Aynı veri, boyut ve adım hedefiyle yeniden başlatıldığında plan kaldığı yerden sürer.

Kayıt dizini `data/orgu-1b`, `data/orgu-1.5b` veya `data/orgu-3b` olur. `405m` hedefle seçilirse `data/orgu-405m` kullanılır. Boyutun varsayılanı `405m` olarak kalır. Bu boyutta hedef verilmezse eski süre tabanlı plan ve `data/orgu405` dizini kullanılır. Yeni bir deney için önceki koşunun dizinini ayrı saklayın.

Mac'e modelin `base` klasörünü aktardıktan sonra aynı sorularla karşılaştırın. Son komut için `lm/cache/common.json` gerekir.

```sh
.venv/bin/python lm/pretrain/test_tr.py contrasts --folder data/orgu-1b/base
.venv/bin/python lm/pretrain/capitals.py --folder data/orgu-1b/base
.venv/bin/python lm/pretrain/test_tr.py corpus --folder data/orgu-1b/base
```

405M v0.1'in 1,58 milyar tokendaki beş alan ortalaması 1,5574 BPB. Düşük değer daha iyi. Başkent sorularında serbest üretim, uzun mesafeli kişi uyumu ve renk takibini ayrı raporlayın. Farklı sayıda token görmüş modeller arasındaki farkı yalnızca boyuta bağlamayın.

### Devam eğitimi

Yeni karışımla devam eğitimi, ana koşunun kaydından ağırlıklar ve AdamW momentleriyle başlar. `ORGU_INIT` yalnızca yeni koşunun kendi `latest.pt` dosyası yoksa okunur. Sonraki başlatmalar kendi kaydından sürer. `ORGU_LR_START` verilirse learning rate için yeniden warmup yapılmaz. İlk adımda bu değerle başlar ve son adımda neredeyse sıfıra doğrusal olarak iner. Ana 1,08B koşusu 3e-5 ile bitti. Daha yüksek bir başlangıç değeri unutmayı artırabilir. Hangi değerin daha iyi olduğunu kısa bir A/B denemesiyle seçin.

```sh
export ORGU_SIZE=1b
export ORGU_INIT=data/orgu-1b-<ana-koşu>/latest.pt
export ORGU_LR_START=3e-5
export ORGU_EXTRA_VAL=cosmos=data/blend/pilot/Cosmos.val,fineweb=data/blend/pilot/FineWeb2-HQ.val,mogan=data/blend/pilot/Mogan.val,wiki=data/blend/pilot/Wiki-Tr-Plus.val
```

`ORGU_EXTRA_VAL` her validation noktasında ana BİLGEM validation'ına ek olarak her dosyadan `seed` 81 ile en çok 64 blok ölçer ve sonuçları `validation_extra` satırına yazar. Ana validation seti baytlarının %98,7'si sentetik olan BİLGEM kaynaklarından gelir. Bu yüzden doğal Türkçedeki gelişmeyi bu ek satırlardan izleyin. Pilot dosyalarının her biri yaklaşık 16 bloktur. Daha güvenilir bir ölçüm için daha büyük ve eğitimle örtüşmeyen doğal metin dosyaları kullanın.

`ORGU_MICRO_BATCH` 64'ü bölmeli. Micro-batch plana yazılır, aynı koşu farklı bir değerle sürdürülemez. `warm.py` ve yeni `train.py` çalışma zamanı özetini değiştirir. Eski CUDA deneme kaydı geçersizdir, yeni bir GPU denemesi gerekir.

22 Aralık'ta ölçülenler:

- 51.142. adım kaydından başlatma, kayıttaki validation loss değerini birebir verdi (1,96398). Micro-batch 8 ile 10 adım sorunsuz tamamlandı.
- Ek doğrulama, nat/token: Cosmos 3,059, FineWeb2-HQ 4,143, Mogan 3,290, Wiki 3,453. Ana BİLGEM doğrulaması 1,964. Pilot dosyaları küçük olduğundan bunlar karşılaştırma için kaba değerlerdir.
- Rastgele verili hız testi: micro-batch 4 için 24.312–25.060, micro-batch 8 için 25.453 token/sn. Micro-batch hızı belirgin artırmıyor.
- `torch.compile` Liger çekirdekleriyle Triton derleme hatası verdi ve ilk adımda sonlu olmayan gradyan üretti. Bu yüzden `ORGU_COMPILE` kaldırıldı ve verilirse eğitim başlamaz.

```sh
PYTHONPATH=.:lm/pretrain uv run --offline --no-project --python 3.12 --with torch==2.8.0 --with numpy python -m unittest lm/pretrain/test_continue.py
```

2 milyar tokenlık devam karışımı (`/workspace/orgu-bilge-prep/cpt-2b-200m-2212-v1`) bu yükleyiciyle açılır. Dizindeki `data/` bağlantıları üç kökü karşılar. 22 Aralık'taki denemede SHA-256 kontrolleri geçti: 976.576 blok, 15.259 adım, 145 BİLGEM doğrulama dosyası, 128 saniye. Karışımla eğitim için önce aynı kod ve karışımla yeni bir GPU deneme kaydı gerekir. Aynı dizinden örnek:

```sh
export ORGU_SIZE=1b PYTHONPATH=.:lm/pretrain
export ORGU_MIX=mix ORGU_MIX_SHA256="$(cut -c1-64 mix/mix.sha256)"
export ORGU_INIT=../dense-1b-ready-1912-v1/data/orgu-1b-7f4f1673332877c7/latest.pt ORGU_LR_START=3e-5
export ORGU_SMOKE_RECEIPT=<yeni-h100-kaydı.json>
```

Deneme kaydı donanım adını birebir karşılaştırır. Farklı bir GPU türünde sürdürmek için o kartta yeni bir deneme kaydı alın. Kayıt dosyasının 13 GB'lık geçici yazımı için `ORGU_SCRATCH` olarak pod'un yerel diskini kullanın.

### Devam eğitimi sonucu

22–23 Aralık'ta 15.259 adımın tamamı bitti (2.000.027.648 token, LR 3e-5'ten 0'a). Eğitim iki makine kesintisinde son kayıttan sürdürüldü. Sürdürmelerde validation loss kayıttaki değeri tekrarladı. Model [Örgü-1B Base v0.1](https://huggingface.co/aydinozturk/Orgu-1B-Base-v0.1) olarak yayımlandı. Adım adım loss değerleri [orgu-1b-training.json](../../results/orgu-1b-training.json), son ölçüm [orgu-1b-15259-eval.json](../../results/orgu-1b-15259-eval.json) içinde.

| Ölçüm | 51.142. adım | Devam sonrası |
|---|---:|---:|
| Doğal Türkçe ortalama BPB (5 alan) | 1,2990 | 1,2965 |
| Vikipedi / Haber BPB | 1,1161 / 0,8572 | 1,0847 / 0,8123 |
| IMST / OPUS BPB | 1,4979 / 1,6562 | 1,5169 / 1,7046 |
| Kaynak doğrulaması, nat/token (Cosmos, FineWeb2-HQ, Mogan, Wiki) | 3,059 · 4,143 · 3,290 · 3,516 | 2,987 · 4,033 · 3,169 · 3,416 |
| BİLGEM doğrulaması, nat/token | 1,964 | 2,116 |
| Uzun mesafede kişi uyumu (226 çiftlik test) | 34/60 | 56/60 |

Ansiklopedi ve haber metninde kazanç, konuşma dili ve kısa cümlelerde gerileme var. Beş alanın ortalaması neredeyse değişmedi. %25 noktasında kurulan otomatik durdurma ölçütü (1,2993 > 1,2990) eğitimi gereksiz yere durdurdu. Bu kadar küçük farklar için ölçüm gürültüsünü hesaba katan bir eşik kullanın.

### Context uzatma (hazırlık, GPU'da henüz çalıştırılmadı)

`ORGU_CONTEXT` (2048/4096/8192/16384), `ORGU_ROPE_THETA` ve `ORGU_YARN` (ör. `8`) ortam değişkenleri blok
uzunluğunu ve RoPE ayarını belirler. Varsayılanlar 2048 / 10.000 / YaRN yok; mevcut koşular aynen sürer.
Adım başına hedef token sayısı (131.072) sabit kalır: blok sayısı `131072 // T`, mikro grup da aynı oranda
küçülür. RoPE tabloları artık kayıtlara yazılmaz; eski `latest.pt` dosyaları `strip_rope` ile yüklenir.
`export.py` YaRN kullanıldığında `rope_scaling` alanını yazar. `test_context.py`, kısa context kaydından uzun
context modeline geçişi ve RoPE/YaRN tablolarının transformers ile eşleşmesini sınar.
Smoke makbuzu context ayarını da kaydeder; 2048'de alınmış bir makbuz 16384 koşusunu onaylamaz. Ek doğrulama
setleri (`ORGU_EXTRA_VAL`) her context'te 2048'lik bloklarla okunur, böylece kısa context kalitesi önceki
koşularla karşılaştırılabilir kalır. `eval_torch.py`, `generate.py` ve `export.py` RoPE ayarını ortamdan değil
`config.json` ya da kayıttaki plandan okur.

Yayımlanan 1.08B modelin eğitimsiz (zero-shot) uzun context ölçümü (`eval_long.py`,
`results/orgu-1b-context-zeroshot.json`). 50 bin karakterden uzun 12 Vikipedi makalesinde konum aralığına
göre ortalama token loss (nat):

| Ayar | 1024–2048 | 4096–6144 | 8192–12288 |
|---|---:|---:|---:|
| θ=10.000 (şu anki) | 2,57 | 5,82 | 6,82 |
| YaRN ×4 | 2,60 | 2,35 | 3,00 |
| YaRN ×8 | 2,66 | 2,41 | 2,54 |

SFT doğrulama verisinde (8192 token) θ=500.000 uzun aralığı düzeltiyor ama 1024–2048 aralığında loss'u
1,56'dan 2,32'ye çıkarıyor; YaRN ×4 aynı aralıkta 1,62'de kalıyor. Bu yüzden önerilen yol θ'yı değiştirmek
değil, YaRN ×8 ile 16384 context'tir. SFT konuşmalarının %84'ü (7.943/9.428) 16384'e tümüyle sığıyor;
2048'de bu oran %11.

Kısa context'teki bedel (5 alanlı BPB, CPU'da fp32; GPU'daki 1,2965 ile aynı model): YaRN yok 1,2953,
YaRN ×4 1,3030 (+%0,6), YaRN ×8 1,3096 (+%1,1). Kısa bir YaRN eğitimi bu farkı kapatmayı hedefler.
