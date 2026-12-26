"""Run the Spirula pipeline on this PC with the same steps as the Colab notebook.

frames (``sam extract --adaptive``) -> SfM (``sfm auto``) -> quality gate
(largest model, coverage threshold) -> geometry (MoGe-2 normals/depth) ->
``spirula train`` with the web viewer on, so the app can show the splat
growing. Everything lives in ``<data>/spirula/<run_id>/``.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import socket
import subprocess
import threading
import time
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Callable, Literal

from . import settings as S
from ..notebooks.templates.spirula_preprocess_runtime import (
    registered_names, select_training_model, street_requirements, validate_geometry_maps, validate_training_inputs,
)
from ..street.gate import check_street, training_identity

ProgressFn = Callable[[str, float, str, dict], None]
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff", ".bmp"}
DEFAULT_BINARY = Path(r"E:\spirula.exe")
VIEWER_PORT = 7007
BELOW_NORMAL = 0x00004000
# "step   1200/50000 (  2%)  splats 412345  [elapsed 00:01:02.3 | ETA 00:40:00.0]  ... psnr=21.3"
STEP_RE = re.compile(r"step\s+(\d+)\s*/\s*(\d+).*?splats\s+(\d+)(?:.*?ETA\s+([\d:.]+))?(?:.*?psnr=([\d.]+))?")
# Generic "12/381" counters printed by sfm/geometry; only a rough in-phase estimate.
FRACTION_RE = re.compile(r"\b(\d+)\s*/\s*(\d+)\b")


class RunError(RuntimeError):
    """Turkish message for the UI."""


class Cancelled(RunError):
    pass


def find_binary() -> Path:
    """spirula.exe: $SPIRULA_EXE, then E:\\spirula.exe, then PATH."""
    candidates = [os.environ.get("SPIRULA_EXE"), str(DEFAULT_BINARY), shutil.which("spirula")]
    for c in candidates:
        if c and Path(c).is_file():
            return Path(c)
    raise RunError("spirula.exe bulunamadı. SPIRULA_EXE ortam değişkenine yolunu yaz.")


def binary_version(binary: Path) -> str:
    out = subprocess.run([str(binary), "--version"], capture_output=True, text=True, timeout=60,
                         encoding="utf-8", errors="replace")
    return out.stdout.strip().splitlines()[0] if out.stdout.strip() else "?"


def free_port(preferred: int = VIEWER_PORT) -> int:
    for port in [preferred, *range(preferred + 1, preferred + 20)]:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            if s.connect_ex(("127.0.0.1", port)) != 0:
                return port
    raise RunError("Spirula görüntüleyicisi için boş port bulunamadı")


def _num(n: int) -> str:
    return f"{n:,}".replace(",", ".")


def parse_step(line: str) -> dict | None:
    m = STEP_RE.search(line)
    if not m:
        return None
    out = {"step": int(m.group(1)), "total": int(m.group(2)), "splats": int(m.group(3))}
    if m.group(4):
        out["eta"] = m.group(4).split(".")[0]
    if m.group(5):
        out["psnr"] = float(m.group(5))
    return out


def link_dir(link: Path, target: Path) -> None:
    """Prefer a junction, fall back to file hardlinks/copies on restricted filesystems."""
    if not link.exists() and link.resolve().is_relative_to(target.resolve()):
        raise RunError("Çalışma klasörü girdi klasörünün içinde olamaz.")
    if link.exists() or link.is_symlink():
        if link.resolve() != target.resolve():
            raise RunError(f"Eski klasör bağlantısı: {link}")
        return
    try:
        if os.name == "nt":
            import _winapi

            _winapi.CreateJunction(str(target.resolve()), str(link))
        else:
            link.symlink_to(target.resolve(), target_is_directory=True)
    except OSError:
        # CreateJunction can leave an empty directory behind on WinError 5.
        if link.exists():
            if link.resolve() != link.absolute() or any(link.iterdir()):
                raise
            link.rmdir()

        def link_or_copy(source, dest):
            try:
                os.link(source, dest)
            except OSError:
                shutil.copy2(source, dest)
        shutil.copytree(target, link, copy_function=link_or_copy)


@dataclass
class LocalRunRequest:
    run_id: str
    input_mode: Literal["video", "images", "dataset"]
    input_path: Path
    settings: S.SpirulaSettings
    name: str = ""
    additional_videos: tuple[Path, ...] = ()
    mask_model: Path | None = None


@dataclass
class _Ctx:
    binary: Path
    workspace: Path
    on_progress: ProgressFn
    cancelled: Callable[[], bool]
    manifest: dict = field(default_factory=dict)
    phase_progress: dict = field(default_factory=dict)

    @property
    def logs(self) -> Path:
        return self.workspace / "logs"

    def save(self) -> None:
        (self.workspace / "manifest.json").write_text(json.dumps(self.manifest, indent=2, ensure_ascii=False),
                                                      encoding="utf-8")

    def run(self, label: str, args: list[str], phase: str, accepted=(0,),
            on_line: Callable[[str], None] | None = None) -> tuple[int, str]:
        """Run one Spirula command, streaming its output to logs/<label>.log; returns (code, log text)."""
        self.logs.mkdir(parents=True, exist_ok=True)
        log_path = self.logs / f"{label}.log"
        self.manifest.setdefault("commands", {})[label] = args
        self.save()
        last_msg = [0.0]
        with log_path.open("w", encoding="utf-8") as log:
            log.write("COMMAND: " + subprocess.list2cmdline(args) + "\n")
            proc = subprocess.Popen(args, cwd=self.workspace, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                    text=True, encoding="utf-8", errors="replace", bufsize=1,
                                    creationflags=BELOW_NORMAL if os.name == "nt" else 0)
            stop = threading.Event()

            def watchdog():
                while not stop.wait(1.0):
                    if self.cancelled() and proc.poll() is None:
                        _kill_tree(proc)

            threading.Thread(target=watchdog, daemon=True).start()
            try:
                for line in proc.stdout:
                    log.write(line)
                    log.flush()
                    if on_line:
                        on_line(line)
                    else:
                        m = FRACTION_RE.search(line)
                        if m and 0 < int(m.group(2)) and int(m.group(1)) <= int(m.group(2)):
                            frac = min(0.99, int(m.group(1)) / int(m.group(2)))
                            self.phase_progress[phase] = max(self.phase_progress.get(phase, 0.0), frac)
                        if time.time() - last_msg[0] > 2 and line.strip():
                            self.on_progress(phase, self.phase_progress.get(phase, 0.0), line.strip()[:160], {})
                            last_msg[0] = time.time()
                code = proc.wait()
            finally:
                stop.set()
                if proc.poll() is None:
                    _kill_tree(proc)
        text = log_path.read_text(encoding="utf-8", errors="replace")
        if self.cancelled():
            raise Cancelled("İptal edildi")
        if code not in accepted:
            tail = "\n".join(text.splitlines()[-25:])
            raise RunError(f"{label} {code} koduyla bitti. Log: {log_path}\n{tail}")
        return code, text


def _kill_tree(proc: subprocess.Popen) -> None:
    """Stop the command and its children (a .cmd wrapper or helper processes would keep the pipe open)."""
    if os.name == "nt":
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(proc.pid)], capture_output=True)
    else:
        proc.kill()


def _video_fps(video: Path) -> float:
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        raise RunError("Video kare hızı için ffprobe gerekli (ffmpeg kur).")
    out = subprocess.run([ffprobe, "-v", "error", "-select_streams", "v:0", "-show_entries",
                          "stream=avg_frame_rate,r_frame_rate", "-of", "json", str(video)],
                         capture_output=True, text=True, timeout=120)
    stream = json.loads(out.stdout)["streams"][0]
    return float(Fraction(stream.get("avg_frame_rate") or stream["r_frame_rate"]))


def _images(folder: Path) -> list[Path]:
    return sorted(p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)


def _pick_model(dataset: Path, image_names: set[str]) -> tuple[Path, dict]:
    try:
        return select_training_model(dataset, image_names)
    except (OSError, ValueError) as exc:
        raise RunError(f"SfM: {exc}") from exc


def run_local(req: LocalRunRequest, data_root: Path, on_progress: ProgressFn,
              cancelled: Callable[[], bool] = lambda: False, binary: Path | None = None) -> dict:
    run = S.resolve(req.settings)
    ws = Path(data_root) / "spirula" / req.run_id
    ws.mkdir(parents=True, exist_ok=True)
    ctx = _Ctx(binary or find_binary(), ws, on_progress, cancelled,
               {"run_id": req.run_id, "name": req.name, "input_mode": req.input_mode,
                "input_path": str(req.input_path), "settings": run.as_dict(), "status": "running",
                "started_at": time.time()})
    ctx.save()
    b = str(ctx.binary)
    dataset = ws / "dataset"
    dataset.mkdir(exist_ok=False)

    # 1. Images
    on_progress("spirula_frames", 0.0, "Kareler hazırlanıyor", {})
    if req.input_mode == "video":
        videos = (req.input_path, *req.additional_videos)
        image_dir = dataset / "images"
        extraction = []
        for i, video in enumerate(videos, 1):
            if video.name.casefold().startswith(("test_", "eval_")):
                raise RunError(f"Test videosu eğitim girdisi olamaz: {video}")
            if not video.is_file():
                raise RunError(f"Video bulunamadı: {video}")
            prefix = f"input_{i:02d}" if len(videos) > 1 else ""
            dest = image_dir / prefix
            dest.mkdir(parents=True, exist_ok=False)
            rate = _video_fps(video)
            skip = S.frame_skip(rate, run.fps)
            adaptive = not run.street_gate
            args = S.extract_args(b, str(video), str(dest), skip, adaptive=adaptive)
            if req.mask_model:
                args += ["--model", str(req.mask_model), "--mask-mode", "image", "--mask-keep", "background",
                         "--text", "person;car;bus;truck;motorcycle;bicycle", "--dilate-ratio", "0.04",
                         "--mask-out", str(dataset / "masks" / prefix)]
            ctx.run("frame_extract" + prefix, args, "spirula_frames")
            if req.mask_model and not (dataset / "masks" / prefix).is_dir():
                raise RunError(f"SAM maskeleri üretilmedi: {video}")
            if not _images(dest):
                raise RunError(f"Video kare üretmedi: {video}")
            extraction.append({"prefix": prefix, "input": str(video), "source_fps": rate,
                               "skip": skip, "nominal_fps": rate / skip, "adaptive": adaptive})
        ctx.manifest["extraction"] = extraction
        (dataset / "extraction.json").write_text(json.dumps(extraction, indent=2), encoding="utf8")
        capture_kind = "video"
    else:
        src = req.input_path
        if not src.is_dir():
            raise RunError(f"Klasör bulunamadı: {src}")
        image_dir = src / "images" if (src / "images").is_dir() else src
        source_root = image_dir.parent if image_dir.name.lower() == "images" else src
        capture_kind = "video" if run.street_gate else "individual"
        link_dir(dataset / "images", image_dir)
        if (source_root / "masks").exists():
            if source_root == image_dir:
                raise RunError("Görüntüler ve maskeler ayrı images/ ve masks/ klasörlerinde olmalı.")
            link_dir(dataset / "masks", source_root / "masks")
        for filename in ("extraction.json", "timestamps.json", "holdout.json", "preprocess_settings.json"):
            if (source_root / filename).is_file():
                shutil.copy2(source_root / filename, dataset / filename)
        if req.input_mode == "dataset" and (source_root / "sparse").is_dir():
            if not any((source_root / "sparse").glob("*/images.bin")):
                raise RunError("Boş veya eksik sparse/ modeli.")
            link_dir(dataset / "sparse", source_root / "sparse")
    image_dir = dataset / "images"
    images = _images(image_dir)
    if len(images) < 10:
        raise RunError(f"En az 10 görüntü gerekli; bulunan: {len(images)}")
    image_names = {p.relative_to(image_dir).as_posix() for p in images}
    on_progress("spirula_frames", 1.0, f"{len(images)} kare", {"images": len(images)})

    try:
        ctx.manifest["inputs"] = validate_training_inputs(dataset, image_names)
        min_sources = street_requirements(dataset, run.street_gate, run.street_min_sources)
    except (OSError, ValueError) as exc:
        raise RunError(str(exc)) from exc
    ctx.save()

    # 2. SfM. Each folder is a sequence with its own intrinsics.
    if not any((dataset / "sparse").glob("*/images.bin")):
        on_progress("spirula_sfm", 0.0, f"SfM ({run.sfm_quality}) başlıyor", {})
        prefixes = tuple(sorted({p.parent.relative_to(image_dir).as_posix() for p in images}))
        args = S.sfm_args(b, str(dataset / "images"), str(dataset), run,
                          "video" if min_sources else capture_kind, sequences=prefixes)
        _, text = ctx.run("sfm", args, "spirula_sfm", accepted=(0, 3))
        if "RESULT:" not in text:
            raise RunError("SfM sonucu doğrulanamadı. logs/sfm.log dosyasını incele.")
    best, report = _pick_model(dataset, image_names)
    ctx.manifest["sfm"] = report
    if min_sources:
        try:
            street = check_street(dataset, min_sources=min_sources, fps=run.fps,
                                  output=dataset / "street_report.json")
        except (ValueError, OSError) as exc:
            raise RunError(f"Sokak denetimi: {exc}") from exc
        ctx.manifest["street"] = street
        ctx.save()
        if not street["passed"] or Path(street["model_path"]).resolve() != best.resolve():
            raise RunError(f"Sokak denetimi başarısız: {street['failures']}")
    ctx.save()
    if (report["coverage"] < S.MIN_REGISTERED_COVERAGE or report["dominant_component_share"] < S.MIN_DOMINANT_COMPONENT_SHARE) \
            and not run.allow_partial:
        raise RunError(f"SfM kapsamı yetersiz: {report['coverage']:.0%} kare kayıtlı, en büyük parça "
                       f"%{report['dominant_component_share'] * 100:.0f}. 'Kısmi modele izin ver' ile devam edebilirsin.")
    on_progress("spirula_sfm", 1.0, f"SfM: {report['registered_images']}/{report['input_images']} kare kayıtlı", report)

    # Geometry and training both read the selected model as sparse/0.
    train_ds = ws / "train_dataset"
    (train_ds / "sparse").mkdir(parents=True, exist_ok=True)
    link_dir(train_ds / "images", image_dir)
    if ctx.manifest["inputs"]["masks"]:
        link_dir(train_ds / "masks", dataset / "masks")
    # Snapshot the selected model: a source dataset can be moved or overwritten later.
    shutil.copytree(best, train_ds / "sparse" / "0")
    names = registered_names(train_ds / "sparse" / "0" / "images.bin")

    # 3. Geometry. Even a clean process exit is insufficient without valid maps.
    on_progress("spirula_geometry", 0.0, f"Geometri ({run.geometry_model})", {})
    code, log = ctx.run("geometry", S.geometry_args(b, str(train_ds), run), "spirula_geometry", accepted=(0, -11))
    try:
        ctx.manifest["geometry"] = validate_geometry_maps(train_ds, names, run.generate_depth,
                                                           S.GEOMETRY_MAX_SIZE, code, log)
    except (ValueError, OSError) as exc:
        raise RunError(f"Geometri: {exc}") from exc
    if code:
        ctx.manifest["geometry_warning"] = "Geometri çıkış hatası (-11). Tüm haritalar doğrulandı."
    ctx.save()
    on_progress("spirula_geometry", 1.0, "Geometri hazır", {})

    # 4. Training with the live viewer
    port = free_port()
    viewer_url = f"http://127.0.0.1:{port}"
    out_prefix = ws / "outputs"
    info = {"viewer_url": viewer_url, "total": run.iterations}
    on_progress("spirula_train", 0.0, "Eğitim başlıyor", info)

    last: dict = {}

    def on_line(line: str) -> None:
        st = parse_step(line)
        if st:
            last.update(st)
            on_progress("spirula_train", st["step"] / max(st["total"], 1),
                        f"{_num(st['step'])}/{_num(st['total'])} adım · {_num(st['splats'])} splat", {**info, **st})

    ctx.run("train", S.train_args(b, str(train_ds), "sparse/0", str(out_prefix), run, viewer_port=port),
            "spirula_train", on_line=on_line)
    plys = sorted((out_prefix / "training").rglob("splat.ply"), key=lambda p: p.stat().st_mtime)
    if not plys:
        raise RunError("Eğitim bitti ama splat.ply bulunamadı")
    # result/ holds only the final splat, so the viewer's "every .ply is a frame" rule sees one frame.
    result_dir = ws / "result"
    result_dir.mkdir(exist_ok=True)
    final = result_dir / "splat.ply"
    final.unlink(missing_ok=True)
    try:
        os.link(plys[-1], final)
    except OSError:
        shutil.copy2(plys[-1], final)
    train = {k: last[k] for k in ("step", "total", "splats", "psnr") if k in last}
    ctx.manifest["training_identity"] = training_identity(final, train_ds / "sparse" / "0", ws)
    ctx.manifest.update({"status": "completed", "splat": str(final), "train": train, "finished_at": time.time()})
    ctx.save()
    on_progress("spirula_export", 1.0, "Splat hazır", {"splat": str(final), **train})
    return {"splat_path": str(final), "ply_dir": str(result_dir), "workspace": str(ws), "sfm": report,
            "train": train, "settings": run.as_dict()}
