# Tauri + React + Typescript

## Sokak görüntüleyicisi

Proje kökünde seçili eğitim çıktısını paketleyin. `--run`, mevcutsa `manifest.json` içindeki eğitim kimliğini doğrular. Manifesti olmayan eski bir sonuçta PLY ve **eğitime giren aynı** COLMAP modeli için birlikte `--ply` ve `--model` verin.

```powershell
python scripts/export_street.py --run .\runs\trial --slug trial-A --source A --title "Sydney · A"
python scripts/export_street.py --ply .\runs\trial\splat.ply --model .\runs\trial\dataset\sparse\0 --slug trial-B --source B --index-fps 4 --up 0 0 1
Set-Location frontend
npm ci
npm run dev -- --host 127.0.0.1
```

**Zaman tabanı önemlidir.** Ölçülmüş zamanlar varsa `dataset/timestamps.json` otomatik okunur. Alternatif olarak `--timestamps dosya.json` verin. Bu durumda `--index-fps` kullanmayın. Zaman verisi yoksa `--index-fps` dosya adındaki sayacın saniyede kaç birim arttığını ifade eder. Örneğin 4 fps çekimden 00000, 00002, 00004 kareleri tutulduğunda dışa aktarıcıda **--index-fps 4**, ardışık tutulan karelerin hızını isteyen `backend.street` denetiminde **--fps 2** kullanılır. Dışa aktarılan nominal zamanlar 0, 0,5 ve 1 saniyedir. Otomatik tur sabit hızla ilerler.

Her kaynak için ayrı bir `--slug` kullanın. Aynı modeldeki A ve B rotaları ortak dönüşümü paylaşır. `--up 0 0 1` yalnızca +Z yukarı olan model için uygundur. Varsayılan, kameralardan tahmini yukarı yönüdür. `--reference A_00000.jpg A_00040.jpg 10` örneği iki kamera merkezi arasındaki **doğrusal mesafe** bağımsız olarak 10 metre ölçüldüyse geçerlidir. Ölçüm yoksa mesafeler görsel ölçek birimidir. `--half-width` varsayılan 0,5 birimdir. Koridor, kamera yüksekliğinin eğimini izler. Duvar veya kaldırım engelleri algılanmaz.

**Interactive → Sokaklar** altında çıkan dünyayı seçin. Katalog, dışa aktarım sırasında `worlds/_index/output/streets.json` dosyasına yazılır. Menü odak değişiminde ve beş saniyede bir yenilenir. Aynı adı yeniden dışa aktardıysanız sahneyi tekrar açın. Doğrudan [tur](http://127.0.0.1:1420/?street=trial-A&play=1) veya [rotanın ortasından serbest uçuş](http://127.0.0.1:1420/?street=trial-A&free=1&at=0.5) başlatılabilir. Tek başına gezinti için API sunucusu gerekmez.

- WASD ile hareket edin, fareyi sürükleyerek bakın. Shift hızlandırır.
- F ile serbest uçuşa geçin. Q aşağı, E yukarı gider. F tekrar basıldığında ayrıldığınız konuma ve bakışa dönersiniz. Rotanın dışında eksik veya bozuk yüzeyler görünebilir.
- Kaydırıcı doğrudan bir rota konumuna döner. **Rotayı izle** merkez çizgisinde oynatır.
- **Kapsama → Sokak analizi** için API gerekir. Kamera örnek sayısını, birden çok kaynaktan görülen yüzeyleri, dar görüş açılarını ve seçili karedeki boş alanı gösterir.

This template should help get you started developing with Tauri, React and Typescript in Vite.

## Recommended IDE Setup

- [VS Code](https://code.visualstudio.com/) + [Tauri](https://marketplace.visualstudio.com/items?itemName=tauri-apps.tauri-vscode) + [rust-analyzer](https://marketplace.visualstudio.com/items?itemName=rust-lang.rust-analyzer)
