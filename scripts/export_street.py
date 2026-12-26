"""Export one continuous camera source and its trained PLY for Interactive."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.coverage.detect import detect
from backend.image_to_scene.street import export_street


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", default="", help="Training folder containing manifest.json")
    p.add_argument("--ply", default="")
    p.add_argument("--model", default="")
    p.add_argument("--slug", required=True)
    p.add_argument("--title")
    p.add_argument("--source", help="One source folder or filename prefix, e.g. A")
    p.add_argument("--up", nargs=3, type=float)
    p.add_argument("--reference", nargs=3, metavar=("IMAGE_A", "IMAGE_B", "METERS"),
                   help="Measured straight-line distance between two camera centers")
    p.add_argument("--half-width", type=float, default=0.5, help="Lateral limit in display units")
    p.add_argument("--timestamps", type=Path)
    p.add_argument("--index-fps", type=float, help="Filename counter increments per second before subsampling")
    p.add_argument("--worlds", type=Path, default=ROOT / "worlds")
    a = p.parse_args()
    if not a.run and not (a.ply and a.model):
        p.error("Specify --run or both --ply and --model")
    ply, model = detect(a.run, a.ply, a.model)
    times = a.timestamps or model.parent.parent / "timestamps.json"
    marks = json.loads(times.read_text(encoding="utf-8-sig")) if times.exists() or a.timestamps else None
    print(export_street(ply, model, a.worlds, a.slug, a.title, source=a.source,
                        up=a.up, reference=a.reference, width=a.half_width, timestamps=marks, fps=a.index_fps))
    print(f"http://localhost:1420/?street={a.slug}&play=1")


if __name__ == "__main__":
    main()
