# Örgü • Türkçe tokenizer ailesi

[![Colab’de Aç](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/aydinozturk/turkce-tokenizer/blob/main/colab_test.ipynb)

Colab’de **Çalışma zamanı → Tümünü çalıştır** seçeneğiyle tokenizer’ı ve dil modelini CPU üzerinde deneyebilirsiniz. Kendi metniniz için `metin` alanını değiştirip ilgili hücreyi yeniden çalıştırın.

Örgü, her ön parçayı mümkün olan en az sayıda tokenla kodlar. Eşit uzunluktaki seçeneklerde Türkçe kök ve ek sınırlarını tercih eder.

- **Örgü-88K v2** [BİLGEM metinleriyle sıfırdan eğitildi](v2/README.md). Hazır sözlük depoda. Bilge sözlüğü ve Hugging Face erişimi gerektirmez. Önceki üç test alanında Bilge tokenizerına göre ortalama %10,96 daha az token üretti.
- **Örgü-88K v1** [Bilge sözlüğünden seçilen](BILGE.md) 88.000 kimliği kullanır. [Bilge ile geliştirilmiştir](https://bilge.gov.tr/license).
- **Örgü-52K** bu projede eğitilen 52.000 parçayı ve üç kontrol kimliğini kullanır. Colab örneği bu sürümü çalıştırır.

**13.465.000 parametrede** beş test alanının ortalama kaybı Örgü-52K için 1,8304, Örgü-88K v1 için 1,8682, Örgü-88K v2 için 1,8872 ve Bilge tokenizerlı model için 1,8992 bit/bayt oldu. Örgü-88K v2 testte en az tokenı üretti. Örgü-52K beş alanın tamamında en düşük kaybı verdi. Tam eğitim tek başlangıçla yapıldı.

[9B mimari ve bütçe taslağı](lm/plan9b/README.md) · [175.076 metinde eşit parametreli karşılaştırma](lm/EQUAL.md) · [8.192 metinde üç başlangıçlı deney](lm/MATCHED.md)

[Hugging Face · 18 model](https://huggingface.co/aydinozturk/turkce-tokenizer) · [Tokenizer araştırması](TOKENIZER.md) · [Dil modeli raporu](lm/README.md) · [Lisanslar](NOTICE.md)

**Aydın ÖZTÜRK** · Apple Silicon / MLX

## Hızlı başlangıç

Tokenizer için Python 3.12 yeterlidir. GitHub kopyasında ana model ağırlıkları da bulunur.

```bash
git clone https://github.com/aydinozturk/turkce-tokenizer.git
cd turkce-tokenizer
uv venv --python 3.12
source .venv/bin/activate
uv pip install -r requirements.txt
python orgu.py " öğrencilerimizden"
python -m unittest
```

```python
from orgu import Orgu52

tok = Orgu52()
ids = tok.encode(" öğrencilerimizden")
print(ids)                            # [4481, 18825]
print([tok.decode([i]) for i in ids]) # [' öğrenci', 'lerimizden']
assert tok.decode(ids) == " öğrencilerimizden"
```

### Örgü-88K v2

```python
from orgu import Orgu88V2
tok = Orgu88V2()
ids = tok.encode(" öğrencilerimizden")
assert ids == [4359, 51584]
assert tok.decode(ids) == " öğrencilerimizden"
```

Komut satırında `python orgu.py --size 88-v2 " öğrencilerimizden"` çalıştırın. V1 ve v2 aynı sayıda kimliğe sahip olsa da sözlükleri farklıdır. Her dil modeli kendi eğitildiği tokenizerla kullanılmalıdır.

### Örgü-88K v1

[Veri hazırlığı ve Bilge erişimi](BILGE.md#çalıştırma) ile genişletilmiş sözlük seçimini bir kez tamamlayın. Eğitim dosyaları ve C++17 derleyicisi gerekir. Seçim listesi zaten varsa doğrudan tokenizerı çalıştırabilirsiniz.

```bash
python prune_bilge.py --expanded
python orgu.py --size 88 " öğrencilerimizden"
```

```python
from orgu import Orgu88

tok = Orgu88()
ids = tok.encode(" öğrencilerimizden")
print(ids)  # [7155, 25160]
assert tok.decode(ids) == " öğrencilerimizden"
```

Önceki çalışmalardaki Ek-52K ve Ek-88K, sırasıyla Örgü-52K ve Örgü-88K olarak adlandırıldı. Eski kimlikler, model yolları ve `from ek import Ek` çağrısı korunuyor. İki sürümün token kimlikleri farklıdır.

### Örgü-52K ile 11M modeli çalıştırma

Apple Silicon üzerinde aynı sanal ortamda aşağıdaki komutları çalıştırın. Model özel MLX mimarisi kullanır.

```bash
uv pip install -r lm/requirements.txt
python lm/verify.py lm/runs/corpus-ek-73
python lm/score.py "Ankara'da" "Ankara'de"
python lm/generate.py lm/runs/corpus-ek-73 "Anadolu'da" --count 32
```

Bu temel model metin tamamlama ve olasılık ölçümü için eğitildi. Sohbet eğitimi görmedi. Yanlış bilgi, tekrarlanan ifadeler ve konu değişiklikleri üretebilir.

## Örgü-52K ile önceki 11M deneyinin bulguları

4.897 test kaydında her alanın bit/bayt değerine eşit ağırlık verildi. Düşük değer daha iyi. Uzun eğitimde aynı metinler ve aynı mimari kullanıldı.

| Yöntem | Tek başına | Eğitim belleğiyle |
|---|---:|---:|
| Örgü-52K | 1,8140 | **1,6325** |
| Min (Türkçe tercihleri kapalı) | **1,8121** | 1,6344 |
| Standart BPE | 1,8293 | 1,6388 |

Örgü'nün kaybı standart BPE'ye göre **%0,83** daha düşüktü. Min ile farkın güven aralığı sıfırı kapsıyordu. En büyük kazanım, model tahminlerini eğitimdeki benzer dizilerin devamlarıyla birleştirince geldi. Örgü'nün kaybı **%10,01** düştü. Kişi uyumu testinde ise doğru sayısı 201'den 183'e geriledi.

Üç farklı başlangıçla yapılan kısa eğitimlerde Örgü, ortalama kayıpta BPE'yi %0,72 ve bonur'u %0,91 geçti. [Deneyler ve sınırlar](lm/README.md) · [Ham ölçümler](lm/corpus.csv) · [Üç tekrar](lm/repeats.json)

## Dağıtım

- GitHub'da kaynak kodu, Örgü-52K sözlükleri, ana model ve karşılaştırma sonuçları bulunur. Hugging Face kopyası diğer 17 modelin ağırlıklarını da içerir.
- Eğitim metinlerini geri oluşturabilen token akışı ve bellek dizini yayımlanmadı. Bellekli sonuçları yeniden üretmek için [eğitim yönergesini](lm/README.md#yeniden-üretme) izleyin.
- Özgün kod ve model ağırlıkları üzerindeki proje sahibine ait haklar [MIT](LICENSE) kapsamındadır. BOUN tabanlı lemma listesi ve üçüncü taraf kaynaklar için [atıflara ve koşullara](NOTICE.md) bakın.
