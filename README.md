# Trafik İşaretlerinde Küçük Nesne Tespiti: Çözünürlük ve Tiling Etkisi

Derin öğrenme dersi projesi. YOLOv8s ve Faster R-CNN (ResNet50-FPN) ile küçük trafik işareti tespitinde **girdi çözünürlüğünün** ve **tiling'in (SAHI)** etkisi; iki veri setinde (GTSDB, TT100K alt kümesi), ortak bir pycocotools değerlendirmesiyle ve her konfigürasyon için 3 seed ile ölçülür.

## Ana bulgular (test seti, ortalama ± std, 3 seed)

**GTSDB, YOLOv8s: çözünürlük**

| Girdi | mAP@0.5:0.95 | AP_small | FPS (T4) |
|---|---|---|---|
| 320 | 0,526 ± 0,004 | 0,185 ± 0,033 | 112 |
| 480 | 0,686 ± 0,007 | 0,484 ± 0,017 | 89 |
| 640 | 0,762 ± 0,020 | 0,616 ± 0,042 | 72 |
| 960 | 0,834 ± 0,011 | 0,729 ± 0,016 | 43 |
| 1280 | 0,835 ± 0,004 | 0,762 ± 0,010 | 40 |

**GTSDB: Faster R-CNN ve tiling**

| Model | Girdi | mAP@0.5:0.95 | AP_small |
|---|---|---|---|
| Faster R-CNN | 640 | 0,611 ± 0,004 | 0,368 ± 0,021 |
| Faster R-CNN | 1280 | 0,766 ± 0,002 | 0,642 ± 0,008 |
| YOLOv8s + tiling | 1280 | 0,826 ± 0,005 | 0,738 ± 0,010 |

**TT100K alt kümesi (2048 × 2048), YOLOv8s**

| Konfigürasyon | mAP@0.5:0.95 | AP_small | AP_large |
|---|---|---|---|
| 640 tam görüntü | 0,604 ± 0,008 | 0,434 ± 0,019 | 0,857 ± 0,014 |
| 1280 tam görüntü | 0,706 ± 0,001 | 0,607 ± 0,007 | 0,850 ± 0,015 |
| 640 kırpım + SAHI | 0,673 ± 0,010 | 0,594 ± 0,008 | 0,742 ± 0,016 |

Özet: çözünürlük küçük işaretlerde en güçlü kaldıraç (YOLOv8s için 960'tan sonra plato). YOLOv8s 640, Faster R-CNN 1280 ile aynı doğrulukta yaklaşık 8 kat hızlı. Tiling GTSDB'de kazanç sağlamadı; TT100K'da 640 tam görüntüye göre iyileştirdi ama 1280 tam görüntüyü ne doğrulukta ne hızda geçti. Faster R-CNN ayarlanmadı, bu yüzden model sıralaması genellenemez. Ayrıntılar raporda.

## Veri setleri

- **GTSDB** ([Houben ve ark., 2013](https://benchmark.ini.rub.de/gtsdb_dataset.html)): 600 etiketli görüntü (1360 × 800), 4 kategoriye gruplandı (yasaklayıcı, tehlike, zorunlu, diğer). 30 karelik bloklarla sızıntısız bölme: 390 / 90 / 120 görüntü.
- **TT100K** ([Zhu ve ark., 2016](https://cg.cs.tsinghua.edu.cn/traffic-sign/)), Kaggle'daki türetilmiş sürüm (`braunge/tt100k`): 2048 × 2048 görüntülerden 900 görüntülük alt küme (600 / 150 / 150), 3 kategori, uyarı işareti açısından zenginleştirilmiş. TT100K lisansı ticari olmayan kullanım içindir, **veri bu repoda yoktur**. `06_tt100k_veri_hazirlama.ipynb` alt kümeyi sıfırdan üretir (seed 0).

## Repo yapısı

```
notebooks/   Colab not defterleri (aşağıdaki sırayla)
src/driver.py  TT100K eğitimlerini oturum kesintilerine dayanıklı çalıştıran sürücü (kilit dosyası, resume)
results/results_log.csv  Tüm koşuların sonuç günlüğü (Drive'daki dosyanın kopyası)
figures/     Rapor ve sunum şekilleri
```

## Çalıştırma sırası

Tüm not defterleri Google Colab (GPU: T4/L4) için yazıldı ve verileri `/content/drive/MyDrive/trafficsigndetection` altında bekler. Kendi Drive yoluna göre yolları ayarla.

| # | Not defteri | Ne yapar |
|---|---|---|
| 1 | `01_gtsdb_yolov8s_egitim` | GTSDB kurulumu, YOLOv8s eğitimi (5 çözünürlük × 3 seed), flip ablation |
| 2 | `02_gtsdb_faster_rcnn_egitim` | Faster R-CNN 640 / 1280, 3 seed |
| 3 | `03_gtsdb_degerlendirme` | Ortak pycocotools değerlendirmesi, `results_log.csv` |
| 4 | `04_gtsdb_hiz_ve_tiling` | FPS ölçümü, SAHI tiling |
| 5 | `05_gtsdb_hata_analizi_ve_demo` | Hata analizi, demo videosu |
| 6 | `06_tt100k_veri_hazirlama` | TT100K alt kümesi ve 640 × 640 kırpımlar |
| 7 | `07_tt100k_egitim` | TT100K 640 / 1280 / tile640 eğitimi |
| 8 | `08_tt100k_degerlendirme_ve_hiz` | Değerlendirme, SAHI ayarları, hız |
| 9 | `09_sonuc_sekilleri` | Şekil 1–3 |

Not: Not defterleri çalışma sırasında yazıldı ve çıktıları temizlendi. Hücreler büyük ölçüde kronolojik, bazıları oturum sıfırlandıktan sonra tekrar çalıştırmak içindir (Drive bağlama, veri açma, pip kurulumu). Baştan sona tek seferde çalıştırılarak doğrulanmadı.

## Değerlendirme protokolü

- Test seti, `conf=0,001`, `max_det=100`, aynı pycocotools betiği iki model için.
- AP_small / AP_medium / AP_large COCO eşikleriyle.
- Çok seed'li sonuçlar: ortalama ± standart sapma (n-1), 3 seed.
- Test sonuçları her zaman `best.pt` ağırlıklarından alınır.
- Hız: tek GPU (Colab T4), ısınma sonrası, tek seed. YOLO süreleri Ultralytics'in model süresi dökümünden, Faster R-CNN ve tiling elle zamanlandı; TT100K hızları uçtan uca (görüntü okuma dahil) ve GTSDB hızlarıyla karşılaştırılamaz.

## Sürümler

Ultralytics 8.4.x. Diğerlerini (`torch`, `torchvision`, `sahi`, `pycocotools`) Colab'da `pip list` ile kontrol edip `requirements.txt`'e sabitle.

## Sınırlılıklar

Küçük test setleri (GTSDB 167, TT100K 366 kutu), ayarlanmamış Faster R-CNN, tek seed hız ölçümü, zenginleştirilmiş TT100K alt kümesi. Tiling'in TT100K'daki AP_large kaybının nedeni belirsiz.

## Kaynaklar

- Houben ve ark., GTSDB, IJCNN 2013.
- Zhu ve ark., TT100K, CVPR 2016.
- Ren ve ark., Faster R-CNN, NeurIPS 2015.
- Akyon ve ark., SAHI, ICIP 2022.
- Singh ve Davis, SNIP, CVPR 2018.
- Ultralytics YOLOv8.
