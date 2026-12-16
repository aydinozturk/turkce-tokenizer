# Örgü-405M Base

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
