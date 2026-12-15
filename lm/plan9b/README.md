# Örgü v2 ile 9B ön eğitim taslağı

Bu dizin [mimari ayarlarını](config.json), [boyut kontrolünü](check.py) ve [maliyet hesabını](estimate.py) içerir. 9B eğitim koşusu yapılmadı. Model ağırlığı bulunmuyor.

## Mimari

Örgü-88K v2 ile sıfırdan nedensel dil modelleme için 40 katman, 4.096 gizli boyut, 32 sorgu ve 8 anahtar/değer başı, 14.336 SwiGLU ara boyutu, RMSNorm ve 4.096 token bağlam öneriyoruz. Paylaşılan giriş ve çıkış tablosu 88.000 satır. Hugging Face LlamaForCausalLM mimari uygulamasını kullanıyoruz. Bilge veya Llama ağırlıkları alınmıyor. 9.084.932.096 parametre var. Kimlikler Örgü-88K v2 sözlüğüne sabitlenmeli. Bilge veya v1 modelinde yalnızca tokenizerı değiştirerek bu modeli elde edemeyiz.

```sh
uv run --no-project --python 3.12 --with torch==2.8.0 --with transformers==4.57.3 --with pyahocorasick==2.3.1 lm/plan9b/check.py
python lm/plan9b/estimate.py --gpus 8 --hourly 5.29
```

İlk komut 9B ağın parametrelerini PyTorch meta aygıtında doğrular. CPU'da yalnızca iki katmanlı minyatür bir sürümde tek eğitim adımı çalıştırır. Bu deneme 9B performansı veya donanım kapasitesi ölçümü değildir.

## Veri ve aşamalar

1. V2'nin [dört veri kaynağındaki](../../v2/README.md) 68,29 GB temiz eğitim metnine, her kaynaktan ayrılan 1.000 kaydın ilk 1.500 karakterinde ölçülen token/bayt oranını uyguladık. Yaklaşık 9,06 milyar token bulduk. Tam metin sayımı ve ek temizleme bu tahmini değiştirir. Matematik, hikâye ve web kaynakları sentetik. Doğal Türkçe metin, diyalog, bilim ve teknik yazılar için izinleri uygun başka kaynaklar gerekli. Aynı veriyi yirmi defa tekrarlamak, çeşitlendirilmiş bir derlemle aynı sonucu garanti etmez.
2. İlk denemede 350–500M ölçeğinde veri kalitesini ve Örgü-52K ile v2 farkını test edin. Yeni değerlendirme metinleri ayırın. Yakın kopya ve alıntı taraması yapın. Token sayısı, bit/bayt ve Türkçe dilbilgisi ölçülerini takip edin. Token sayısı avantajı doğrudan 9B ölçekte kalite artışı anlamına gelmez.
3. 9B için aynı sunucuda hızlı bağlantılı 8 H200 ve BF16 ile FSDP veya ZeRO-3, aktivasyon kontrol noktaları, verimli dikkat ve parçalara bölünmüş çıktı kaybı kullanmayı öneriyoruz. Sadece BF16 ağırlıklar yaklaşık 18,17 GB. Parametre başına 16 bayt varsayan AdamW düzeni aktivasyonlar hariç yaklaşık 145,36 GB tutar. [H200 SXM 141 GB](https://www.nvidia.com/en-us/data-center/h200/) üzerinde standart tek kartlı kurulumun belleği yetersiz kalır. Daha düşük bellekli alternatifler için verim ayrıca ölçülmeli.
4. Tam koşudan önce 100–300 adımlık gerçek donanım testi yapın. Etkin token/s, tepe bellek, ağ trafiği ve kayıt sonrası kaldığı yerden devam etme testine göre maliyeti güncelleyin. Sıfırdan ön eğitimi, sohbet hedefleniyorsa ayrıca talimat eğitimi ve güvenlik değerlendirmesi izler.

## Hesaplama senaryoları

[Chinchilla çalışmasındaki](https://arxiv.org/abs/2203.15556) veri ve parametre ölçeklemesinden hareketle parametre başına yaklaşık 20 tokenı bir planlama senaryosu olarak aldık. 180 milyar zorunlu alt sınır veya kalite garantisi değildir. [Yaklaşık 6 × parametre × token](https://arxiv.org/pdf/2401.02954#page=10) işlem ve iletişim dahil kart başına 250–400 etkin TFLOP/sn varsaydık. Bu hızlar ölçülmedi. [Runpod Secure Cloud](https://www.runpod.io/pricing) H200 liste fiyatı için 5,29 USD/GPU-saat kullanıldı.

| Senaryo | GPU-saat | 8 kartla süre | Yalnız GPU maliyeti |
|---|---:|---:|---:|
| 9,06 milyar token | 343–549 | 1,8–2,9 gün | 1.814–2.902 USD |
| 180 milyar token | 6.814–10.902 | 35,5–56,8 gün | 36.044–57.671 USD |

Veri lisansları, depolama, kesintiler, başarısız denemeler, değerlendirme süreleri ve talimat eğitimi dahil değildir. Kesin bütçe için ölçülen toplam token/s değerini kullanın. Eğitim saniyesi, hedef token sayısının toplam token/s değerine bölümüdür.
