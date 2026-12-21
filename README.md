# S&P 500 Analysis

S&P 500 şirketlerini temel değerleme, analist hedefleri ve sınanmış model sinyalleriyle karşılaştıran karar paneli.

- Önceki panel: `https://merdoqc.github.io/SP500-Analysis/`
- Yeni panel: `https://merdoqc.github.io/SP500-Analysis/panel/`

## Klasörler

- `backend/`: günlük güncelleme, bölünme düzeltmesi, puanlama, performans ölçümü ve FastAPI.
- `ml/`: ortak özellik kodu, aday modeller, ileriye yürüyen sınama ve aylık iş.
- `data/prices/`: ayda bir CSV olarak ham kapanışlar. `data/corporate_actions.json`: bölünme ve ayrılmalar.
- `data/forecasts/forecasts.json`: yayınlanmış tahminler. Sonradan değiştirilmez; sonuçlar `data/performance.json` dosyasında hesaplanır.
- `docs/`: GitHub Pages sitesi. `docs/panel/` derleme gerektirmeyen kaynak koddur. Önceki panelin kaynak kodu depoda yoktur.
- `notebooks/` ve `backend/models/`: Rev 2 arşivi; güncel akışta kullanılmaz.

## Otomatik işler

| İş | Zaman | Ne yapar |
|---|---|---|
| Günlük güncelleme | Hafta içi kapanış sonrası ve ertesi sabah | Yalnızca kapanmış seansları ekler, kaçanları tamamlar, bölünmeleri düzeltir |
| Tam güncelleme | Ayın 2'si | Modelleri 13 yıllık veriyle sınar, temel veriyi ve puanları yeniler |

İkisi de aynı iş akışıdır (`update-data.yml`, `kapsam`: `gunluk` veya `tam`).

### Panelden güncelleme

Yeni paneldeki **Günlük güncelle** ve **Tümünü güncelle** tuşları bu işi başlatır. İlk kullanımda yalnızca bu depoya ve yalnızca **Actions: Read and write** iznine sahip, süreli bir GitHub anahtarı (fine-grained token) istenir. Anahtar tarayıcıda saklanır, depoya yazılmaz. `merdoqc.github.io` altındaki diğer siteleriniz aynı tarayıcı deposunu paylaşır; bu yüzden anahtara başka izin vermeyin.

## Model kuralı

1. Her tarihte model yalnızca sonucu o gün bilinen verilerle eğitilir ve o günkü endeks üyeleri kullanılır.
2. Model, dönemin ilk %60'ında seçilir. Fark küçükse basit olan alınır.
3. Seçilen model, ayrılmış son dönemde bir kez sınanır. Eşikler `ml/evaluate.py` içindeki `GATE` değerleridir.
4. Bilanço verisi SEC EDGAR'dan gelir ve yalnızca dosyalandığı günden sonra kullanılır (`ml/filings.py`). Sonradan düzeltilen rakamlar geçmişe taşınmaz.
5. Eşiği geçemezse ML'nin puandaki ağırlığı sıfırdır. Tahmin "gölge" olarak kaydedilir ve yalnızca sonucu izlenir.

Eşikleri sonuca bakarak değiştirmek sınamayı geçersiz kılar.

### Grafik örüntüleri

`ml/patterns.py` grafik formasyonlarını, çeyrek raporu olaylarını ve ikisinin birleşimlerini tarar. Örüntüler eski yıllarda aranır, son beş yılda sınanır. Aynı ayda görülen olaylar tek gözlem sayılır ve eşik deneme sayısına göre yükseltilir. Sonuç `data/pattern_report.json` dosyasında ve panelin **Örüntüler** sekmesindedir. SEC dosyalama günü kullanılır; kâr basın açıklaması çoğu zaman bundan birkaç gün öncedir.

### Teknik yöntemler

`ml/technical.py`, Fibonacci, RSI, MACD, Ichimoku gibi 24 yöntemi her hissede son 3 ay, 6 ay, 1 yıl ve 5 yıl için ölçer. Sinyaller her güncellemede, karne haftada bir ve tam güncellemede yenilenir. "Gerçekçi beklenti", geçmiş doğruluğu benzer olan yöntemlerin sonraki üç aydaki gerçek tutma oranıdır.

### Hisse karnesi, yönetici işlemleri ve kâr tahminleri

- **Karne** (`docs/panel/calc.js`, `reportCard`): 14 basit kontrol. Eksik veri eksi sayılmaz, puanı değiştirmez.
- **Yönetici işlemleri** (`ml/insiders.py`): SEC'in çeyreklik Form 4 setlerinden açık piyasa alım satımları örüntü taramasında sınanır. Son 6 ay Yahoo'dan gösterilir.
- **Kâr tahmini değişimi** (`backend/estimates.py`): ücretsiz geçmişi olmadığı için ayda bir kaydedilir ve canlı izlenir; puana girmez.

### Genel puanın takibi

Her ayın ilk güncellemesinde puanlar `data/scores/` altına kaydedilir. En yüksek ve en düşük 25 hissenin sonraki getirisi **Model karnesi** sekmesinde görünür. Temel hedef, değerleme yöntemlerinin ortancasıdır; yöntemler 3 kattan fazla ayrışır veya hedef fiyattan aşırı uzaklaşırsa puanda nötr sayılır.

### SEC iletişim ayarı

SEC, otomatik erişimde ulaşılabilir bir e-posta ister. Depoda **Settings → Secrets and variables → Actions** altında `SEC_CONTACT` adlı bir secret oluşturun (örnek: `Ad Soyad ad@ornek.com`). Ayar yoksa tam güncelleme yine çalışır, ama bilanço kullanan modeller sınanmaz.

## Bilinen sınırlar

- Yahoo'da artık bulunmayan eski üyeler sınamada eksiktir. Kapsam oranı `data/model_report.json` dosyasında yazar.
- Yahoo şirket ayrılmalarını bazen kesirli "bölünme" olarak bildirir, bazen hiç bildirmez. %40'ı aşan açıklanamayan değişimler "doğrulayın" uyarısı alır; ayrılma ise `corporate_actions.json` dosyasına elle eklenir.
- Panel yatırım tavsiyesi değildir.

## Yerel çalıştırma

```bash
pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m backend.update_data            # fiyatları güncelle
python -m backend.update_data --offline  # eldeki arşivden yeniden üret
python -m http.server -d docs            # http://localhost:8000/panel/
```

API: `uvicorn backend.api:app --reload`. `POST /refresh`, `X-Refresh-Token` başlığını `REFRESH_TOKEN` ortam değişkeniyle karşılaştırır.
