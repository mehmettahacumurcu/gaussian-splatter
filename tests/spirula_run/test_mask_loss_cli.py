"""Opt-in, GPU-backed regression against the installed Spirula Studio CLI."""
import os
import re
import struct
import subprocess

import pytest
from PIL import Image

from backend.spirula_run import settings as S


@pytest.mark.skipif(not os.environ.get("SPIRULA_MASK_TEST_EXE"), reason="set SPIRULA_MASK_TEST_EXE for Vulkan")
def test_black_rectangle_removes_rgb_loss(tmp_path):
    binary = os.environ["SPIRULA_MASK_TEST_EXE"]
    sparse = tmp_path / "sparse/0"
    sparse.mkdir(parents=True)
    (tmp_path / "images/clip").mkdir(parents=True)
    (tmp_path / "masks/clip").mkdir(parents=True)
    (sparse / "cameras.bin").write_bytes(struct.pack("<QiiQQ4d", 1, 1, 1, 128, 128, 115, 115, 64, 64))
    with (sparse / "points3D.bin").open("wb") as f:
        f.write(struct.pack("<Q", 1024))
        for i in range(1024):
            f.write(struct.pack("<Q3d3BdQ", i+1, (i%32-16)/16, (i//32-16)/16,
                                3.+(i%7)*.05, 100, 100, 100, 0, 0))
    with (sparse / "images.bin").open("wb") as f:
        f.write(struct.pack("<Q", 12))
        for i in range(12):
            # Identical views: the sampler can pick any frame without changing the loss.
            f.write(struct.pack("<i7di", i+1, 1, 0, 0, 0, 0, 0, 0, 1))
            f.write(f"clip/{i:02d}.png".encode()+b"\0"+struct.pack("<Q", 0))
    mask = Image.new("L", (128, 128), 255)
    mask.paste(0, (24, 24, 104, 104))
    for i in range(12):
        mask.save(tmp_path / f"masks/clip/{i:02d}.png")

    def first_loss(masked, changed):
        image = Image.new("RGB", (128, 128), (12, 12, 12))
        if changed:
            image.paste((255, 255, 255), (32, 32, 96, 96))
        for i in range(12):
            image.save(tmp_path / f"images/clip/{i:02d}.png")
        run = S.resolve(S.SpirulaSettings(preset="baseline", generate_depth=False, appearance=False))
        prefix = tmp_path / f"out-{masked}-{changed}"
        args = S.train_args(binary, str(tmp_path), "sparse/0", str(prefix), run)
        # The Vulkan CLI reports placeholder metrics (psnr=0) in its first progress line.
        for flag, value in {"--num-iterations": "2", "--max-steps": "2", "--load-normals": "0",
                            "--normal-supervision-weight": "0", "--load-masks": str(int(masked))}.items():
            args[args.index(flag) + 1] = value
        result = subprocess.run(args, cwd=tmp_path, capture_output=True, timeout=120, encoding="utf8", errors="replace")
        log = result.stdout + result.stderr
        (tmp_path / (prefix.name + ".log")).write_text(log, encoding="utf8")
        match = re.search(r"rgb_loss=([0-9.e+-]+).*?psnr=[1-9]", log)
        assert result.returncode == 0 and match, log[-3000:]
        return float(match[1])

    losses = [first_loss(m, c) for m in (True, False) for c in (False, True)]
    print("Masked original/changed, control original/changed:", losses)
    assert losses[0] == pytest.approx(losses[1], abs=1e-5)
    assert abs(losses[2] - losses[3]) > 0.01
