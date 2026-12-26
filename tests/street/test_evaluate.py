import json

import numpy as np
import pytest

from backend.street import check_street
from backend.street.evaluate import _solve, _verify, compare
from backend.street.holdout import split
from tests.coverage.helpers import write_model


def test_split_never_carries_geometry_and_blocks_renamed_test_bytes(tmp_path):
    source, out = tmp_path / "source", tmp_path / "split"
    for clip in "AB":
        directory = source / "images" / clip
        directory.mkdir(parents=True)
        for i in range(10):
            (directory / f"{i}.jpg").write_bytes(f"{clip}{i}".encode())
    (source / "sparse").mkdir()
    (source / "masks" / "A").mkdir(parents=True)
    (source / "masks" / "A" / "0.png").write_bytes(b"mask")
    manifest = split(source, out, "B", start=6, stop=9, buffer=2)
    assert manifest["test"] == [f"B/{i}.jpg" for i in (6, 7, 8)]
    assert manifest["buffer"] == ["B/4.jpg", "B/5.jpg", "B/9.jpg"]
    assert len(manifest["train"]) == 14
    assert (out / "train/masks/A/0.png").is_file()
    assert not (out / "train/sparse").exists()
    assert not (out / "train/images/B/4.jpg").exists()
    assert not (out / "train/images/B/6.jpg").exists()
    model = write_model(out / "train/sparse/0", manifest["train"], [np.eye(4)] * 14)
    assert _verify(out / "test", model, out / "train/images")[0] == manifest["test"]
    extra = out / "train/images/B/unregistered.jpg"
    extra.write_bytes(b"B6")
    with pytest.raises(ValueError, match="Test/buffer"):
        _verify(out / "test", model, out / "train/images")
    extra.unlink()
    (out / "train/images/A/0.jpg").write_bytes(b"B6")
    with pytest.raises(ValueError, match="Test/buffer"):
        _verify(out / "test", model, out / "train/images")
    assert check_street(out / "train", fps=4)["leaked_images"] == ["A/0.jpg"]


def test_duplicate_bytes_cannot_cross_split(tmp_path):
    source = tmp_path / "dataset"
    (source / "images").mkdir(parents=True)
    for name in ("A_1.jpg", "B_1.jpg"):
        (source / "images" / name).write_bytes(b"duplicate")
    with pytest.raises(ValueError, match="another name"):
        split(source, tmp_path / "split", "B")


def test_pnp_on_known_landmarks_with_outliers():
    rng = np.random.default_rng(9)
    xyz = rng.uniform([-2, -2, 4], [2, 2, 10], size=(50, 3))
    K = np.array([[500., 0, 320], [0, 500., 240], [0, 0, 1.]])
    projected = (xyz + [1., -1., 0.]) @ K.T
    uv = projected[:, :2] / projected[:, 2:3]
    uv[:7] += 60
    pose = _solve(xyz, uv, K)
    assert pose["inliers"] == 43
    np.testing.assert_allclose(np.array(pose["w2c"])[:3, 3], [1., -1., 0.], atol=1e-4)
    assert _solve(xyz[:8], uv[:8], K) is None


def test_compare_uses_only_common_poses_and_same_test_bytes():
    def report(names):
        return {"poses": {n: {"raw": {"psnr": float(n), "ssim": .8, "lpips": .2}} for n in names},
                "test": {n: n for n in "123"}, "calibration": {}, "localized": len(names),
                "missing": sorted(set("123") - set(names)), "ply_sha256": "x"}
    a, ab = report("12"), report("23")
    result = compare(a, ab)
    assert result["common"] == ["2"]
    assert result["AB"]["raw_common"]["psnr"] == 2.
    assert result["A"]["missing"] == ["3"]
    ab["test"]["1"] = "changed"
    with pytest.raises(ValueError, match="identical"):
        compare(a, ab)
    assert "NaN" not in json.dumps(result)
