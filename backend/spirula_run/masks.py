"""Generate keep masks for one ordered clip at a time, preserving original stems."""
from __future__ import annotations

import argparse
import shutil
import subprocess
import tempfile
from pathlib import Path

from backend.notebooks.templates.spirula_preprocess_runtime import image_files


def mask_clip(binary: str, frames: Path, masks: Path, model: Path | None, shape: str = "",
              tracked: Path | None = None,
              prompt: str = "person;car;bus;truck;motorcycle;bicycle") -> int:
    """Black removes distractions. A static shape intersects the tracked keep region."""
    from PIL import Image

    files = image_files(frames)
    if not files or any(p.parent != frames for p in files):
        raise ValueError("Expected one non-empty directory per clip")
    if len({p.stem.casefold() for p in files}) != len(files):
        raise ValueError("Duplicate mask stems")
    if not model and not shape and not tracked:
        raise ValueError("Specify --model, --tracked and/or --shape")
    if masks.exists() and any(masks.iterdir()):
        raise FileExistsError(f"Choose an empty mask directory: {masks}")
    masks.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=masks.parent) as work:
        stage = Path(work) / "masks"
        stage.mkdir()
        if model:
            # SAM enumerates its own inputs. Zero-pad names so numeric and lexical
            # traversal agree even for filenames such as 1.jpg, 2.jpg, 10.jpg.
            ordered = Path(work) / "frames"
            ordered.mkdir()
            for i, image in enumerate(files):
                target = ordered / f"{i:08d}{image.suffix}"
                try:
                    target.hardlink_to(image)
                except OSError:
                    shutil.copy2(image, target)
            tracked = Path(work) / "track"
            subprocess.run([binary, "sam", "track", "--model", str(model), "--text", prompt,
                            "--frames", str(ordered), "--out", str(tracked),
                            "--max-size", "0", "--dilate-ratio", "0.04",
                            "--detect-every", "3", "--lang", "en"], check=True)
        if tracked:
            names = {p.name for p in tracked.glob("*.png")}
            prefix = "frame_" if "frame_00000.png" in names else ""
            expected = {f"{prefix}{i:05d}.png" for i in range(len(files))}
            if names != expected:
                raise ValueError(f"SAM masks must be contiguous and match one naming scheme. "
                                 f"Missing: {sorted(expected - names)[:5]}, extra: {sorted(names - expected)[:5]}")
            for i, image in enumerate(files):
                shutil.copy2(tracked / f"{prefix}{i:05d}.png", stage / (image.stem + ".png"))
        if shape:
            subprocess.run([binary, "sam", "mask", str(frames), "--shape", shape,
                            "--out", str(stage), "--lang", "en"], check=True)
        fractions = []
        for image in files:
            with Image.open(image) as source, Image.open(stage / (image.stem + ".png")) as mask:
                mask.load()
                if mask.size != source.size or mask.mode != "L" or not mask.getbbox():
                    raise ValueError(f"Invalid/empty mask for {image}")
                fractions.append(mask.histogram()[0] / (mask.width * mask.height))
        print(f"Excluded pixels min/mean/max = {min(fractions):.2%} / "
              f"{sum(fractions)/len(files):.2%} / {max(fractions):.2%}")
        if masks.exists():
            masks.rmdir()
        stage.rename(masks)
    return len(files)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("frames", type=Path)
    parser.add_argument("masks", type=Path)
    parser.add_argument("--binary", default="spirula")
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--model", type=Path, help="SAM 3 .ggml checkpoint")
    inputs.add_argument("--tracked", type=Path, help="SAM frame_00000.png or 00000.png in lexical source order")
    parser.add_argument("--shape", default="", help='e.g. "rect 0,0,1,1; -rect 0.79,0,1,0.13"')
    print("Validated masks:", mask_clip(**vars(parser.parse_args())))


if __name__ == "__main__":
    main()
