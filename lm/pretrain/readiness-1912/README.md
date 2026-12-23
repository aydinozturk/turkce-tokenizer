# Örgü 1,08B · eğitim öncesi CPU doğrulaması (19 Aralık 2026)

Bu dizindeki dosyalar Codex oturumunun bellekte tuttuğu betiklerden birebir yeniden üretildi.
Mac'te çalıştırılmaz. Yalnız RunPod'da, `orgu-bilge-prep-200` ağ diskine bağlı CPU makinesinde çalışır.

## Ne yapar

1. `fetch_public.py` ortak testlerin kamuya açık kaynaklarını sabit SHA-256 değerleriyle `/tmp/orgu-ref` altına indirir.
2. `superset.py` ortak test kümesini bu kaynaklardan yeniden oluşturur.
3. `pilot_rebuild.py` yedi pilot doğrulama dosyasını yeniden üretir ve rapordaki SHA-256 ile karşılaştırır.
4. `reference.py` 32 tokenlık ve kısa metin izlerini `/tmp/orgu-validation.fps` dosyasına yazar.
5. `dense.py` BİLGEM 145 dosyası ve 1B web paketini tarar, sızan blokları çıkarır, `dense-mix` karışımını ve `cpu-receipt.json` makbuzunu üretir.

Başarı koşulu `cpu.exit` içinde `0` ve günlükte `CPU_PASS`.

## Çalıştırma (RunPod CPU makinesinde)

```bash
cd /workspace/orgu-bilge-prep
bash /path/to/init.sh          # dense-1b-ready-1912-v1 dizinini kurar
cd dense-1b-ready-1912-v1
# bu dizindeki *.py, short.cpp, cpu.sh dosyalarını buraya kopyalayın
nohup setsid timeout --kill-after=20 4400 bash cpu.sh </dev/null >cpu.log 2>&1 & echo $! > cpu.pid
tail -f cpu.log
```

`cpu.sh` başarıda `/tmp/ready_completed` dosyasını oluşturur. Makinenin başlangıç komutundaki bekçi bu dosyayı görünce makineyi durdurur.

## Bütçe

Onaylanan sınır CPU ve H100 testleri için toplam 2 USD, CPU en fazla 90 dakika, H100 en fazla 25 dakika.
CPU fiyatı 0,32 USD/saat. Ana eğitim bu adımda başlatılmaz.

## Sonraki adım

CPU_PASS sonrası H100 NVL üzerinde yeni `dense-mix` ile 10 adımlık eğitim, checkpoint kaydı ve yeniden yükleme testi (`smoke_dense.sh`, `check_resume.py`). Bu test için betik henüz hazırlanmadı.
