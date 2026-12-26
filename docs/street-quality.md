# Sokak çekiminde kamera ve PLY doğrulaması

Komutları proje kökünden çalıştırın. Kalite kontrolü yalnızca Python ve NumPy gerektirir. Konumlandırma için OpenCV ile SciPy, CPU görüntüleyicisi için ayrıca plyfile, Numba ve scikit-image kurulu olmalıdır. CUDA yolunda projenin PyTorch, gsplat, pytorch-msssim ve LPIPS bağımlılıkları gerekir.

## 1. Testi haritalamadan önce ayırın

Her klibi kendi klasöründe tutun. Örnek bir başlangıç dizini `kaynak/images/A/A_00000.jpg`, `kaynak/images/B/B_00000.jpg` ve varsa aynı alt dizinlerde `kaynak/masks/A/A_00000.png` içerir. Aynı fotoğrafın farklı bir adla kopyalanması da test sızıntısıdır.

```sh
python -m backend.street.holdout kaynak ayrim --source B --start 220 --buffer 8
```

Sıra numaraları doğal dosya sırasındaki sıfır tabanlı konumlardır. Bu örnekte B'nin 220. konumundan sonuna kadarı test, önündeki 8 kare tampon olur. Belirli bir aralık için `--stop` ile hariç bitiş konumu verilebilir. Tampon aralığın iki yanında uygulanır. En güçlü deney için üçüncü, bağımsız bir yürüyüşü `--source C` ile bütün olarak ayırın. Ortadan uzun bölüm çıkarmak gerçek zaman dizisinde boşluk oluşturur. Böyle bir klibi iki ayrı sekans olarak hazırlayın.

Araç yeni ve boş bir hedefte `train/images`, `test/images`, varsa maskeler ve iki tarafta `holdout.json` üretir. Eski kamera modellerini taşımaz. SHA-256 özeti aynı olan bir kare iki gruba giremez. Yeniden sıkıştırılmış kopyalar ve görüntüce çok benzer komşular için bu denetim yeterli değildir. Eğitim ve SfM girdisi yalnızca `ayrim/train` olmalıdır. A ve A+B için A karelerini sabit tutun. A koşusunda B'yi tamamen çıkarın ve her koşu için SfM'yi baştan çalıştırın.

## 2. Kameraları denetleyin

```sh
python -m backend.street deney/A/dataset --min-sources 1 --fps 4 --output A-sfm.json
python -m backend.street deney/AB/dataset --fps 4 --output AB-sfm.json
```

Girdi bir `images` dizini ve `sparse/N` altında ikili COLMAP tabloları içerir. İlk alt klasör kaynak kimliğidir. Düz bir klasördeki `A_123.jpg` benzeri adlarda son sayıdan önceki önek kullanılır. En çok geçerli girdi karesi olan tek model seçilir. Hatalı ve tanınmayan girdiler reddedilir. Çıkış kodu başarıda 0, eşik aşımında 1, okunamayan girdide 2 olur.

Zaman özniteliklerinde öncelik sırası şöyledir.

1. `dataset/timestamps.json` dosyasında tüm adların saniye karşılıklarını verin. Örnek biçim `{"A/0.jpg": 0.0, "A/1.jpg": 0.27, "B/0.jpg": 0.0}`. Her kaynağın saati ayrıdır. Tekrarlanan veya eksik zaman reddedilir.
2. `dataset/extraction.json` dosyasındaki `[{"prefix":"A","nominal_fps":3.75,"adaptive":false}]` benzeri kayıtlar düzenli kare örneklemesinin tahminini verir.
3. `--fps` yalnızca çıkarılmış karelerin sabit hızını belirtir. 4 kare/sn dizisinin her ikinci karesini kullanıyorsanız dosya numaraları ikişer artsa da 2 verin. Nominal zamanlar `estimated_timing` uyarısıyla işaretlenir. Adaptif örnekleme gerçek zaman damgası gerektirir.

| Kontrol | Başlangıç eşiği |
| --- | --- |
| Her kaynağın seçili modeldeki kayıt oranı | En az %90 |
| Seçili modelin tüm modellerdeki benzersiz kayıtlara oranı | En az %95 |
| Her klipte ilk ve son kayıt kaybı | Uç başına en çok 1 sn |
| Ardışık kayıtlı kareler arasındaki en uzun süre | En çok 2 sn |
| Gözlem başına medyan ve p95 yeniden izdüşüm hatası | En çok 1 ve 2,5 px |
| Nokta başına farklı görüntü sayısının medyanı | En az 3 |
| Kaynaklar arası bağlantı | En az 30 ortak noktalı bağlantılarla tüm kaynaklara ulaşılmalı |
| Ortak izlerin klip içinde dağılımı | Her klibin her üçte birinde en az 3 ortak nokta |

Bu eşikler ilk eleme içindir. Son iki eşik deneysel seçilmiştir. Bir nokta farklı üçte birlik bölümlerde görüldüyse her birinde bir kez sayılır. Ortak 3B noktanın kamera-merkez doğrultuları kaynak başına birim vektörlerle ortalanır. `quality.pairs` bu iki ortalama yön arasındaki açının medyanını, p90 değerini ve en az 5° olanların sayısını verir. İki kaynak kullanılması tek başına yanal kapsama garantisi vermez.

Spirula nokta hata alanlarına sıfır yazabildiği için hata gerçek 2B gözlemlerden ve kalibrasyondan hesaplanır. Desteklenen COLMAP kamera kimlikleri 0–6'dır. Bilinmeyen kamera modeliyle ölçüm durur. Aynı noktadaki tekrar eden görüntü gözlemleri `duplicate_views` ile raporlanır. Bunlar farklı kamera olarak sayılmaz.

## 3. Sabit haritada test kamerasını bulun

Her iki koşu için test kamerasının aynı kalibrasyonunu kullanın. `kamera.json` için örnek OpenCV biçimi aşağıdadır. Değerleri kendi lensinizin bağımsız ölçümüyle değiştirin. COLMAP'ın piksel merkezi gösteriminden OpenCV'ye dönüştürürken cx ve cy'den 0,5 çıkarın.

```json
{"width":1920,"height":1080,"K":[[1100,0,959.5],[0,1100,539.5],[0,0,1]],"dist":[0,0,0,0]}
```

```sh
python -m backend.street.evaluate --model deney/A/train_dataset/sparse/0 --test ayrim/test --camera kamera.json --output A-poz.json
python -m backend.street.evaluate --model deney/AB/train_dataset/sparse/0 --test ayrim/test --camera kamera.json --output AB-poz.json
python -m backend.street.evaluate --compare A-poz.json AB-poz.json --output ortak.json
```

Araç eğitimden en çok 64 görüntüyü dosya sırasından eşit aralıkla seçer. SIFT özelliklerini sabit COLMAP noktalarının görüntü gözlemlerine iki piksel içinde bağlar. Her test karesinde PnP-RANSAC ile yalnızca kamera pozunu çözer. En az 15 uyumlu eşleşme ve en çok 2 piksel medyan artık aranır. Tekrarlayan cepheler yanlış eşleşme üretebilir. Konumlandırılamayan kareler `missing`, iki koşuda da ölçülebilenler `common` alanındadır. Az sayıda ortak kareyi tüm rota gibi yorumlamayın.

## 4. Dışa aktarılan PLY'yi ölçün

GPU desteği varsa yukarıdaki ilk iki komutta `--model` yerine `--run deney/A` veya `--run deney/AB` kullanmak ham PSNR, SSIM ve LPIPS de üretir. Hızlandırıcı yoksa aşağıdaki CPU yolu kayıtlı pozları tekrar kullanır.

```sh
python -m pip install numba scikit-image
python -m backend.street.cpu_render A.ply A-poz.json --test ayrim/test --common ortak.json --output render/A
python -m backend.street.cpu_render AB.ply AB-poz.json --test ayrim/test --common ortak.json --output render/AB
python -m backend.street.evaluate --compare render/A/metrics.json render/AB/metrics.json --output karsilastirma.json
```

CPU yolunda her PLY kendi poz çözümünün koordinatlarında olmalıdır. Dosyanın özeti kayda geçirilir. Görüntüleyici SH0–3 renklerini, quaternion dönüşlerini ve anizotropik Gauss kovaryansını perspektif izdüşümle değerlendirir. Derinlik sırasıyla siyah zemin üzerine birleştirir. Yakın düzlem 0,01 sahne birimi, düşük geçiren ek varyans 0,3 piksel², alfa eşiği 1/255'tir. Bu klasik EWA yaklaşımı eğiticinin kenar yumuşatma ve görünüm düzeltmesini birebir taklit etmez.

Tam çözünürlükte lens bozulması giderilmiş RGB referansla PSNR ve Gauss pencereli SSIM ölçülür. Yazılar, hareketli nesneler ve zamanla değişen ışık da ölçüme girer. CPU yolu LPIPS üretmez. Aynı test, kalibrasyon ve görüntüleyici ile karşılaştırın. Yalnızca iki modelde de geçerli poz bulunan kareler ortalamaya girer.

## 5. Kapsama ekranı

`manifest.json` içindeki `training_identity` modelin göreli yolunu, kayıtlı kamera adlarını, üç COLMAP tablosunun ve PLY'nin SHA-256 özetini tutar. Uyuşmazlıkta işlem durur. Eski koşularda eğitim için hazırlanmış kopya, o yoksa en çok kayıtlı görüntüsü olan model tercih edilir. Eşitlikte açık seçim istenir.

`POST /coverage` isteğine `"street": true` eklemek, rota başına en çok 128 kamerayı yaklaşık eşit yol aralıklarında örnekler. `coverage.npz` dosyasında `source_count` ve `angle_deg` ayrı ölçümlerdir. Açı, görüş birim vektörlerinin ortalama uzunluğunun ters kosinüsüdür. 5° altındaki veya ikiden az kaynaktan görülen bölgelerin renk puanı en çok 0,49 olur. Bu deneysel sınır geometri doğruluğu ölçümü değildir. `views.json` içindeki `empty_share` düşük çözünürlükte alfa değeri 0,1 altındaki piksel oranıdır. Kapsama görünüşü iğne deliği kamera yaklaşımı kullandığı için geniş açı kenarlarını ayrıca inceleyin.
