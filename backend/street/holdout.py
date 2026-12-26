"""Physically separate a test walk before SfM. Never copy a pre-existing model."""
import argparse
import json
import shutil
from pathlib import Path

from .gate import _natural_order, file_digest, source_name


def split(dataset, output, source, *, start=0, stop=None, buffer=4):
    dataset, output = Path(dataset), Path(output)
    images = dataset / "images"
    if output.resolve().is_relative_to(dataset.resolve()):
        raise ValueError("Use a new directory outside the original dataset")
    names = sorted((p.relative_to(images).as_posix() for p in images.rglob("*") if p.is_file()
                    and p.suffix.lower() in {".jpg", ".png", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}),
                   key=_natural_order)
    clip = [n for n in names if source_name(n) == source]
    stop = len(clip) if stop is None else stop
    if not (0 <= start < stop <= len(clip)) or buffer < 0:
        raise ValueError(f"Invalid test interval for source {source!r} ({len(clip)} images)")
    test = clip[start:stop]
    guard = clip[max(0, start-buffer):start] + clip[stop:stop+buffer]
    reserved = set(test + guard)
    train = [n for n in names if n not in reserved]
    if not train:
        raise ValueError("No training frames remain")
    hashes = {n: file_digest(images / n) for n in names}
    blocked = {hashes[n] for n in reserved}
    if any(hashes[n] in blocked for n in train):
        raise ValueError("A held-out file also exists in training under another name")
    manifest = {"test": test, "buffer": guard, "train": train, "sha256": hashes}
    output.mkdir(parents=True, exist_ok=False)
    for part, frames in (("train", train), ("test", test)):
        root = output / part
        for name in frames:
            target = root / "images" / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(images / name, target)
            mask = (dataset / "masks" / name).with_suffix(".png")
            if mask.is_file():
                target_mask = (root / "masks" / name).with_suffix(".png")
                target_mask.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(mask, target_mask)
        for metadata in ("timestamps.json", "extraction.json"):
            if (dataset / metadata).is_file():
                shutil.copy2(dataset / metadata, root / metadata)
        (root / "holdout.json").write_text(json.dumps(manifest, indent=2), encoding="utf8")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--source", required=True)
    parser.add_argument("--start", type=int, default=0, help="Zero-based frame position, inclusive")
    parser.add_argument("--stop", type=int, help="Exclusive frame position, default end of clip")
    parser.add_argument("--buffer", type=int, default=4, help="Excluded neighbours at each side")
    manifest = split(**vars(parser.parse_args()))
    print(json.dumps({k: len(manifest[k]) for k in ("train", "buffer", "test")}))


if __name__ == "__main__":
    main()
