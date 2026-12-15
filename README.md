# Ek-52K • Türkçe tokenizer ve 11M dil modeli

[![Colab’de Aç](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/aydinozturk/turkce-tokenizer/blob/main/colab_test.ipynb)

Colab’de **Çalışma zamanı → Tümünü çalıştır** seçeneğiyle tokenizer’ı ve dil modelini CPU üzerinde deneyebilirsiniz. Kendi metniniz için `metin` alanını değiştirip ilgili hücreyi yeniden çalıştırın.

**Türkçede daha az token, daha iyi bir dil modeli demek mi?** Bu projede aynı sözlüğü üç farklı şekilde kullanarak ve iki dış tokenizer ile karşılaştırarak bu soruyu sınadım. Ek-52K, her ön parçayı en az sayıda tokenla kodlar. Eşit uzunluktaki seçeneklerde Türkçe kök ve ek sınırlarını tercih eder.

[Hugging Face · 18 model](https://huggingface.co/aydinozturk/turkce-tokenizer) · [Tokenizer araştırması](TOKENIZER.md) · [Dil modeli raporu](lm/README.md) · [Lisanslar](NOTICE.md)

**Aydın ÖZTÜRK** · 10.985.600 parametre · 256 token bağlam · 44.711.936 eğitim hedefi · Apple Silicon / MLX

## Hızlı başlangıç

Tokenizer için Python 3.12 yeterlidir. GitHub kopyasında ana model ağırlıkları da bulunur.

```bash
git clone https://github.com/aydinozturk/turkce-tokenizer.git
cd turkce-tokenizer
uv venv --python 3.12
source .venv/bin/activate
uv pip install -r requirements.txt
python ek.py " öğrencilerimizden"
python -m unittest
```

```python
from ek import Ek

tok = Ek()
ids = tok.encode(" öğrencilerimizden")
print(ids)                            # [4481, 18825]
print([tok.decode([i]) for i in ids]) # [' öğrenci', 'lerimizden']
assert tok.decode(ids) == " öğrencilerimizden"
```

### Modeli çalıştırma

Apple Silicon üzerinde aynı sanal ortamda aşağıdaki komutları çalıştırın. Model özel MLX mimarisi kullanır.

```bash
uv pip install -r lm/requirements.txt
python lm/verify.py lm/runs/corpus-ek-73
python lm/score.py "Ankara'da" "Ankara'de"
python lm/generate.py lm/runs/corpus-ek-73 "Anadolu'da" --count 32
```

Bu temel model metin tamamlama ve olasılık ölçümü için eğitildi. Sohbet eğitimi görmedi. Yanlış bilgi, tekrarlanan ifadeler ve konu değişiklikleri üretebilir.

## Bulgular

4.897 test kaydında her alanın bit/bayt değerine eşit ağırlık verildi. Düşük değer daha iyi. Uzun eğitimde aynı metinler ve aynı mimari kullanıldı.

| Yöntem | Tek başına | Eğitim belleğiyle |
|---|---:|---:|
| Ek-52K | 1,8140 | **1,6325** |
| Min (Türkçe tercihleri kapalı) | **1,8121** | 1,6344 |
| Standart BPE | 1,8293 | 1,6388 |

Ek'in kaybı standart BPE'ye göre **%0,83** daha düşüktü. Min ile farkın güven aralığı sıfırı kapsıyordu. En büyük kazanım, model tahminlerini eğitimdeki benzer dizilerin devamlarıyla birleştirince geldi. Ek'in kaybı **%10,01** düştü. Kişi uyumu testinde ise doğru sayısı 201'den 183'e geriledi.

Üç farklı başlangıçla yapılan kısa eğitimlerde Ek, ortalama kayıpta BPE'yi %0,72 ve bonur'u %0,91 geçti. [Deneyler ve sınırlar](lm/README.md) · [Ham ölçümler](lm/corpus.csv) · [Üç tekrar](lm/repeats.json)

## Dağıtım

- GitHub'da kaynak kodu, Ek sözlükleri, ana model ve karşılaştırma sonuçları bulunur. Hugging Face kopyası diğer 17 modelin ağırlıklarını da içerir.
- Eğitim metinlerini geri oluşturabilen token akışı ve bellek dizini yayımlanmadı. Bellekli sonuçları yeniden üretmek için [eğitim yönergesini](lm/README.md#yeniden-üretme) izleyin.
- Özgün kod ve model ağırlıkları üzerindeki proje sahibine ait haklar [MIT](LICENSE) kapsamındadır. BOUN tabanlı lemma listesi ve üçüncü taraf kaynaklar için [atıflara ve koşullara](NOTICE.md) bakın.
