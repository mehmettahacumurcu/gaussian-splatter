"""Stand-in for spirula.exe: writes what each real command would, so the runner can be tested end to end."""
import struct
import sys
import os
from pathlib import Path
from PIL import Image


def opt(args, name, default=None):
    return args[args.index(name) + 1] if name in args else default


def write_images_bin(path: Path, names: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    (path.parent / "cameras.bin").write_bytes(struct.pack("<QiiQQ4d", 1, 1, 1, 64, 48, 44, 44, 32, 24))
    (path.parent / "points3D.bin").write_bytes(struct.pack("<QQ3d3BdQ4i", 1, 1, 0, 0, 1, 1, 2, 3, .2, 2,
                                                            1, 0, 2, 0))
    with path.open("wb") as f:
        f.write(struct.pack("<Q", len(names)))
        for i, name in enumerate(names, 1):
            f.write(struct.pack("<i7di", i, 1, 0, 0, 0, 0, 0, 0, 1))
            f.write(name.encode() + b"\0")
            f.write(struct.pack("<QddQ", 1, 32, 24, 1) if i <= 2 else struct.pack("<Q", 0))


def main(args):
    if args[:1] == ["--version"]:
        print("spirula 2026.9.24 (fake)")
    elif args[:2] == ["sam", "extract"]:
        out = Path(opt(args, "--out"))
        out.mkdir(parents=True, exist_ok=True)
        for i in range(12):
            Image.new("RGB", (64, 48)).save(out / f"{i:05d}.jpg")
            if "--mask-out" in args:
                masks = Path(opt(args, "--mask-out"))
                masks.mkdir(parents=True, exist_ok=True)
                Image.new("L", (64, 48), 255).save(masks / f"{i:05d}.png")
            print(f"extract {i + 1}/12", flush=True)
    elif args[:2] == ["sfm", "auto"]:
        images = Path(args[2])
        names = sorted(p.relative_to(images).as_posix() for p in images.rglob("*.jpg"))
        keep = names[: int(len(names) * float(__import__("os").environ.get("FAKE_SFM_SHARE", "1")))]
        write_images_bin(Path(opt(args, "--output")) / "sparse" / "0" / "images.bin", keep)
        print("RESULT: ok", flush=True)
    elif args[:1] == ["geometry"]:
        ds = Path(args[1])
        for p in (ds / "images").rglob("*.jpg"):
            rel = p.relative_to(ds / "images").with_suffix(".png")
            normal, depth = ds / "normals" / rel, ds / "depths" / rel
            normal.parent.mkdir(exist_ok=True, parents=True)
            depth.parent.mkdir(exist_ok=True, parents=True)
            Image.new("RGB", (64, 48)).save(normal)
            if "--depth" in args:
                Image.new("I;16", (64, 48), 100).save(depth)
            if os.environ.get("FAKE_BROKEN_MAP"):
                normal.write_bytes(b"bad png")
    elif args[:1] == ["train"]:
        total = int(opt(args, "--max-steps"))
        for step in (1, total // 2, total):
            print(f"step {step:>6}/{total} ({100 * step // total:3d}%)  splats {step * 10}  "
                  f"[elapsed 00:00:01.000 | ETA 00:00:02.000]  rgb_loss=0.1  ssim=0.5  psnr=25.5", flush=True)
        out = Path(opt(args, "--output-dir-prefix")) / "training"
        out.mkdir(parents=True, exist_ok=True)
        (out / "splat.ply").write_bytes(b"ply")
        Path(opt(args, "--output-dir-prefix")).joinpath("args.txt").write_text(" ".join(args))
    else:
        print("unknown", args)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
