"""CPU-only regression tests for camera path and Interactive packaging."""
import json
import math

import numpy as np
import pytest

from backend.compose.plyio import REQUIRED_FIELDS
from backend.image_to_scene.street import street_route, export_street


@pytest.fixture
def model(tmp_path):
    # COLMAP camera faces raw +Z, image down +Y. Raw street at X=11.5,
    # grade +5%. Source B is a different walk, NOT the end of A.
    path = tmp_path / "model"
    path.mkdir()
    (path / "cameras.txt").write_text("1 PINHOLE 800 600 500 500 400 300\n")
    rows = []
    for i, (src, number, z) in enumerate([("A", 1, 0), ("A", 10, 50), ("A", 2, 25),
                                          ("B", 2, -50), ("B", 1, -75)], start=1):
        rows.append(f"{i} 1 0 0 0 -11.5 {z * .05} {-z} 1 {src}_{number}.jpg\n\n")
    (path / "images.txt").write_text("".join(rows))
    return path


def test_transform_spawn_and_grade(model):
    reference = ("A_1.jpg", "A_10.jpg", math.hypot(50, 2.5))
    data = street_route(model, reference=reference, up=[0, -1, 0], width=.8)
    assert data["names"] == ["A_1.jpg", "A_2.jpg", "A_10.jpg"]
    assert data["halfWidth"] == .8
    assert data["length"] == pytest.approx(50)
    assert data["reference"] == reference
    transform = np.array(data["transform"])
    assert np.linalg.det(transform[:3, :3]) == pytest.approx(1)
    for z, pose in zip([0, 25, 50], data["route"]):
        np.testing.assert_allclose(pose, [0, .05 * z, -z, 0, 0], atol=1e-6)
        np.testing.assert_allclose(transform @ [11.5, -.05 * z, z, 1], [*pose[:3], 1], atol=1e-6)
    # A point above and to the right, still in front of the camera.
    np.testing.assert_allclose(transform @ [12.5, -2, 4, 1], [1, 2, -4, 1], atol=1e-6)


def test_order_and_uncalibrated_route(model):
    data = street_route(model, source="B", timestamps={"B_2.jpg": 0., "B_1.jpg": 3.})
    assert data["names"] == ["B_2.jpg", "B_1.jpg"]
    assert data["timestamps"] == [0., 3.]
    assert data["reference"] is None and data["vertical"] == "camera-estimate"
    assert data["length"] == pytest.approx(.3)
    data = street_route(model, fps=4)
    assert data["timing"] == "nominal" and data["timestamps"] == [.25, .5, 2.5]


def test_multiple_routes_share_world_transform(model):
    reference = ("A_1.jpg", "A_10.jpg", 50)
    for ref in (None, reference):
        a = street_route(model, source="A", reference=ref)
        b = street_route(model, source="B", reference=ref)
        assert a["transform"] == b["transform"]
        assert a["route"][0] != b["route"][0]
        assert b["route"][0][2] > 0


def test_gap_prevents_export(model):
    with (model / "images.txt").open("a") as f:
        f.write("6 1 0 0 0 -11.5 2 -501 1 A_11.jpg\n\n")
    with pytest.raises(ValueError, match="large gap"):
        street_route(model)


@pytest.mark.parametrize("opts", [dict(up=[0, 0, 1]), dict(width=0), dict(source="C"),
                                  dict(reference=("A_1.jpg", "A_1.jpg", 1)),
                                  dict(timestamps={}), dict(fps=0)])
def test_reject_degenerate_route(model, opts):
    with pytest.raises(ValueError):
        street_route(model, **opts)


def test_export_and_catalog(model, tmp_path):
    ply = tmp_path / "test.ply"
    fields = "".join(f"property float {k}\n" for k in REQUIRED_FIELDS)
    header = f"ply\nformat binary_little_endian 1.0\nelement vertex 1\n{fields}end_header\n"
    ply.write_bytes(header.encode() + bytes(4 * len(REQUIRED_FIELDS)))
    root = tmp_path / "worlds"
    meta = export_street(ply, model, root, "trial", "Street")
    assert json.loads(meta.read_text())["splats"] == 1
    assert meta.with_suffix(".ply").read_bytes() == ply.read_bytes()
    assert json.loads((root / "_index/output/streets.json").read_text()) == [
        {"slug": "trial", "title": "Street"}]
    with pytest.raises(ValueError):
        export_street(ply, model, root, "../outside")
    ply.write_bytes(header.encode())
    with pytest.raises(ValueError, match="truncated"):
        export_street(ply, model, root, "trial")
    assert meta.with_suffix(".ply").stat().st_size > ply.stat().st_size
