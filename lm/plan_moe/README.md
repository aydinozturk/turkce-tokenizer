# Örgü-2.23B-A1B

Örgü-88K v2 kullanan, sıfırdan eğitime yönelik metin modeli prototipi. [Ayarlar](config.json) ve [kontrol betiği](check.py) hazır. Eğitim ağırlıkları yok. Bu deney bağımsızdır. `lm/pretrain/train.py` hâlâ yalnızca yoğun modelleri eğitir.

[Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) her katmanda 256 uzman arasından sekizini seçer ve bir ortak uzman çalıştırır. Burada aynı ortak uzman fikrini [Transformers Qwen2MoE](https://huggingface.co/docs/transformers/v4.57.3/en/model_doc/qwen2_moe) üzerinden daha küçük ölçekte deniyoruz. Qwen4'ün Gated DeltaNet ve QSA katmanları yerine mevcut Örgü modelindeki GQA yapısını koruyoruz. Qwen ağırlıkları ve sözlüğü kullanılmıyor.

## Kapasite

20 katman, 2.048 gizli boyut, 32 sorgu ve 8 KV başı, 2.048 token bağlam. Her katmanda 8 yönlendirilen uzman ve bir ortak uzman bulunur. Her uzman 1.664 ara boyutlu SwiGLU kullanır. Her token için o katmanın yönlendiricisi iki uzman seçer. Ortak uzmanın katkısını ayrıca öğrenilen bir kapı belirler.

| Bileşen | Toplam | Token başına aktif |
|---|---:|---:|
| Paylaşılan giriş ve çıkış tablosu | 180.224.000 | 180.224.000 |
| Dikkat, normalizasyon ve yönlendirme | 210.167.808 | 210.167.808 |
| Ortak uzmanlar | 204.472.320 | 204.472.320 |
| Seçilen uzmanların havuzu | 1.635.778.560 | 408.944.640 |
| **Toplam** | **2.230.642.688** | **1.003.808.768** |

Çıkışta tüm sözlük için skor hesaplandığından paylaşılan tablo bir kez sayıldı. Tablo hariç aktif sayı 823.584.768. BF16 ağırlıklar 4,15 GiB tutar. FP32 parametre, gradyan ve AdamW'nin iki momentiyle yaklaşık 33,24 GiB gerekir. Aktivasyonlar, geçici tamponlar ve CUDA çalışma alanı bu hesaba dahil değildir.

## Yerel kontrol

Depo kökünde aşağıdaki komutu çalıştırın. Model ağırlığı indirilmez. Tam boyutta parametreler önce PyTorch meta aygıtında sayılır. İki katmanlı küçük ağda kayıp, yönlendirme, ortak uzman gradyanları ve bir AdamW adımı denetlenir. İsteğe bağlı `--full` bayrağı ayrıca tam boyutlu rastgele ağırlıklarla CPU üzerinde kısa bir ileri geçiş çalıştırır. Tek başına FP32 ağırlıklar yaklaşık 8,31 GiB tutar.

```sh
uv run --no-project --python 3.12 --with torch==2.8.0 --with transformers==4.57.3 --with pyahocorasick==2.3.1 lm/plan_moe/check.py --full
```

## İlk deney

- Aynı Örgü tokenizer'ı, veri sırası ve AdamW ile [yoğun 1,08B](../pretrain/README.md) modeli karşılaştırma için kullanın. İkisini hem eşit sayıda token hem de eşit GPU süresinde değerlendirin. Her iki koşuda da hız, tepe bellek ve kayıt sürelerini ölçün.
- Yönlendirme dengeliyse 9,14 milyar tokenlık tek geçişte her katmanın her seçilebilir uzmanına ortalama 2,28 milyar token düşer. Katman başına uzman kullanım oranlarını izleyin. Denge kaybı katsayısı ilk denemede 0,001. Doğrulamada bu yardımcı terimi dil modelleme kaybından ayrı tutun.
- Doğal Türkçe testlerinde bit/bayt, uzun mesafeli kişi uyumu, renk takibi ve serbest yanıt doğruluğunu karşılaştırın. Önceki veri karışımında [baytların %98,68'i sentetik](../../results/orgu88-v2-data.json). Bir uzmanın belirli bir konuda uzmanlaştığını göstermek için ayrı ölçüm gerekir.
- 72 saatin 64 saati gerçek eğitime kalırsa tek geçiş için ortalama 39.664 token/sn, 5 milyar token için 21.702 token/sn gerekir. Bunlar hedef hızlardır. MoE'de yönlendirme ve küçük matris işlemlerinin maliyeti nedeniyle aktif parametre sayısı tek başına hızı göstermez.

## Araç çağrıları

[Örgü SFT hazırlığı ve maskeli kayıp kontrolü](../sft/README.md) özel araç konuşmalarını ön eğitimden sonra kullanmak içindir.
