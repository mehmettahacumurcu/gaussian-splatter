# Sydney sokak pilotunu tekrarlama

Proje kökünde Python ortamını etkinleştirin. Spirula Studio 2026.9.24, FFmpeg ve yerel SAM 3 Q4 modelini kullanın. Aşağıdaki PowerShell örneği boş bir çalışma dizini ve işleme izniniz olan iki kesitten başlar. Dosyalar sıfır tabanlı, 1920×1080 JPEG ve 4 kare/sn olmalı.

| Koşu | Kareler | SfM maskesi | Eğitim maskesi | Adım / üst sınır / çözünürlük |
|---|---|---|---|---|
| A | A'nın 228 karesi | Yok | Yok | 3.000 / 500.000 / yarım |
| A+B | A'dan 114 ve B'den 138 çift indeks | A beyaz, B sağ üst yazı hariç | SAM 3 ve B yazı maskesi | 9.000 / 1.000.000 / tam |

İki bütçe ve örnekleme sıklığı farklı. B'nin katkısını ölçmek için A'yı da A+B içindeki aynı 114 kare, aynı maskeler ve aynı eğitim ayarlarıyla yeniden çalıştırın.

## 1. Kareleri ve testi ayırın

Kaynakları `frames/A/A_00000.jpg`–`A_00227.jpg` ve `frames/B/B_00000.jpg`–`B_00275.jpg` olarak hazırlayın. Aşağıdaki kodu PowerShell'de çalıştırın. Test klasörü kamera çözümünün dışında kalır.

```powershell
@'
import hashlib, json, shutil
from pathlib import Path
for clip, count in [('A', 228), ('B', 276)]:
    root = Path('frames') / clip
    dest = Path('AB/images') / clip
    dest.mkdir(parents=True)
    for i in range(0, count, 2):
        shutil.copy2(root / f'{clip}_{i:05d}.jpg', dest)
test = Path('test/images/B')
test.mkdir(parents=True)
hashes = {}
for i in [1,21,41,59,79,99,119,137,157,177,197,217,235,255,275]:
    image = Path('frames/B') / f'B_{i:05d}.jpg'
    shutil.copy2(image, test)
    hashes['B/' + image.name] = hashlib.sha256(image.read_bytes()).hexdigest()
for folder in ['test', 'AB']:
    Path(folder, 'holdout.json').write_text(json.dumps(dict(test=list(hashes), buffer=[], sha256=hashes)))
'@ | python -
```

Bu 15 test karesi komşu eğitim görüntülerine 0,25 sn uzaklıkta. Tampon yok. Bu test yakın kareler arasındaki görünümü sınar. Bağımsız yürüyüş veya tamponlu kesit için [kamera ve PLY denetimi](street-quality.md) adımlarını izleyin.

## 2. SfM ve geometri

```powershell
$shape = "rect 0,0,1,1; -rect 0.79,0,1,0.13"
spirula sam mask AB/images/A --out AB/masks/A --shape "rect 0,0,1,1"
spirula sam mask AB/images/B --out AB/masks/B --shape $shape
spirula sfm auto AB/images --output AB --quality high --data-type video --camera-mode folder --camera-model opencv --sequence A --sequence B --pairs auto --prefilter-sequential --lang en
python -m backend.street AB --min-sources 2 --fps 2 --output AB/street_report.json
if ($LASTEXITCODE -ne 0) { throw "Kamera denetimi başarısız" }
$report = Get-Content -Raw AB/street_report.json | ConvertFrom-Json
if ($report.selected_model -ne "0" -or @($report.components.PSObject.Properties).Count -gt 1) { throw "Seçili modeli ayrı kökte kullanın" }
spirula geometry AB --model moge2-vitb --max-size 1064 --num-tokens 3600 --normal-format png --depth --depth-units relative --lang en
if ($LASTEXITCODE -ne 0) { throw "Geometri üretilemedi" }
```

Bu örnek tek bir `sparse/0` bekler. Birden fazla bileşen varsa **Yeni Splat → Hazır dataset → Sokak çekimini denetle** yoluyla seçilen modeli ayrı kökte eğitin. Zaman damgaları varsa `AB/timestamps.json` ekleyin. Aksi halde süreler 2 kare/sn üzerinden tahmin edilir.

## 3. SAM ve eğitim

H.264 kopyaları yalnızca SAM girdisidir. Kare sırası korunmalı. Her çıktı kendi özgün JPEG adıyla eşleştirilir. B'nin statik maskesi ile nesne maskesi kesiştirilir. Siyah pikseller kayba katılmaz.

```powershell
$sam = "sam3-q4_0.ggml"
ffmpeg -framerate 4 -start_number 0 -i frames/A/A_%05d.jpg -c:v libx264 -pix_fmt yuv420p A-sam.mp4
ffmpeg -framerate 4 -start_number 0 -i frames/B/B_%05d.jpg -vf "select=not(mod(n\,2)),setpts=N/(2*TB)" -r 2 -c:v libx264 -pix_fmt yuv420p B-sam.mp4
foreach ($clip in "A","B") {
    spirula sam extract "$clip-sam.mp4" --out "check-$clip" --keep 1 --skip 1 --model $sam --mask-mode image --mask-out "raw-$clip" --text "person;car;bus;truck;motorcycle;bicycle" --dilate-ratio 0.04 --lang en
    if ($LASTEXITCODE -ne 0) { throw "SAM başarısız" }
}
python -m backend.spirula_run.masks frames/A A-masks --tracked raw-A
if ($LASTEXITCODE -ne 0) { throw "A maskeleri eksik" }
python -m backend.spirula_run.masks AB/images/B train-masks/B --tracked raw-B --shape $shape
if ($LASTEXITCODE -ne 0) { throw "B maskeleri eksik" }
New-Item -ItemType Directory train-masks/A
Get-ChildItem AB/images/A/*.jpg | ForEach-Object { Copy-Item "A-masks/$($_.BaseName).png" train-masks/A }
Move-Item AB/masks sfm-masks
Move-Item train-masks AB/masks
```

**Yeni Splat** ekranında `AB` klasörünü, 2 kare/sn ve iki kaynak için sokak denetimini seçin. **Hızlı** ön ayarında 9.000 adım, 1 milyon Gaussian ve tam çözünürlük kullanın. Uygulama geometriyi yeniden üretir ve her haritayı doğrular. Tamamlandığında `manifest.json` içindeki `training_identity` seçilen kamera tablolarını ve PLY'yi eşleştirir.

Pilotun ara kayıtlarını da saklamak için aynı eğitim doğrudan şu komutla çalışır. Bu yol uygulamanın dosya doğrulamasını ve manifest yazımını atlar. Yalnızca doğrulanmış girdilerde kullanın.

```powershell
spirula train 3dgs --data AB --colmap-recon-dir sparse/0 --output-dir-prefix masked --output-dir-name training --quality medium --num-iterations 9000 --max-steps 9000 --cap-max 1000000 --steps-per-save 3000 --save-full-checkpoint true --save-only-latest-checkpoint false --train-resolution-divisor 1 --sh-degree 3 --cache-images disk --eval-mode all --mask-dir masks --load-masks 1 --flip-mask 0 --apply-loss-for-mask 0 --load-normals true --normal-supervision-weight 0.01 --load-depths true --depth-supervision-weight 0.01 --device auto --lang en --disable-viewer true --keep-viewer-alive false
```
