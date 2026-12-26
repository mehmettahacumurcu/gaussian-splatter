import json
import struct

import numpy as np
import pytest

from backend.coverage.compute import sample_routes, street_score
from backend.coverage.colmap import read_cameras
from backend.coverage.detect import DetectError, detect
from backend.street import check_street, training_identity
from tests.coverage.helpers import write_model, write_splat


def _component(root, model, names):
    for name in names:
        path = root / "images" / name
        path.parent.mkdir(exist_ok=True, parents=True)
        path.touch()
    return write_model(root / "sparse" / model, names, [np.eye(4)] * len(names))


def _tracks(folder, names, links, offset=0):
    # Known reprojection: PINHOLE fx=fy=500, z=5. Deliberately write zero stored error.
    with (folder / "images.bin").open("wb") as images, (folder / "points3D.bin").open("wb") as points:
        points.write(struct.pack("<Q", len(links)))
        counts = {name: 0 for name in names}
        for pid, group in enumerate(links):
            points.write(struct.pack("<Q3d3BdQ", pid, pid/100, 0., 5., 128, 0, 0, 0., len(group)))
            for name in group:
                points.write(struct.pack("<II", names.index(name)+1, counts[name]))
                counts[name] += 1
        images.write(struct.pack("<Q", len(names)))
        for i, name in enumerate(names, 1):
            images.write(struct.pack("<I7dI", i, 1., *([0.] * 6), 1))
            images.write(name.encode() + b"\0" + struct.pack("<Q", counts[name]))
            for pid, group in enumerate(links):
                if name in group:
                    images.write(struct.pack("<ddq", 320 + pid + offset, 240., pid))


def test_split_82_18_and_sparse_one(tmp_path):
    a = [f"A/{i}.jpg" for i in range(82)]
    b = [f"B/{i}.jpg" for i in range(18)]
    _component(tmp_path, "0", b)
    selected = _component(tmp_path, "1", a)
    ply = write_splat(tmp_path / "splat.ply")
    result = check_street(tmp_path, fps=4)
    assert result["registered_union"] == 100 and result["selected_coverage"] == .82
    assert result["sources"]["B"]["registered"] == 0
    assert not result["passed"] and "B:registration" in result["failures"]
    assert result["model_path"] == str(selected)
    assert detect(str(tmp_path)) == (ply, selected)


def test_manifest_prioritised_and_hash_verified(tmp_path):
    model = _component(tmp_path, "1", ["a.jpg"])
    _component(tmp_path, "0", ["a.jpg", "b.jpg"])
    ply = write_splat(tmp_path / "result" / "splat.ply")
    identity = training_identity(ply, model, tmp_path)
    (tmp_path / "manifest.json").write_text(json.dumps({"training_identity": identity}))
    assert detect(str(tmp_path)) == (ply, model)
    assert detect(str(ply)) == (ply, model)
    (model / "cameras.bin").write_bytes(b"stale")
    with pytest.raises(DetectError):
        detect(str(tmp_path))


def test_tie_requires_explicit_selection(tmp_path):
    model = _component(tmp_path, "1", ["a.jpg"])
    _component(tmp_path, "0", ["b.jpg"])
    ply = write_splat(tmp_path / "splat.ply")
    with pytest.raises(DetectError):
        detect(str(tmp_path))
    assert detect(str(tmp_path), sparse_dir=str(model)) == (ply, model)


def test_shared_disconnected_local_and_corrupt_tracks(tmp_path):
    a = [f"A_{2*i:03d}.jpg" for i in range(9)]
    b = [f"B_{2*i:03d}.jpg" for i in range(9)]
    names = a + b
    model = _component(tmp_path, "0", names)
    _tracks(model, names, [a, b] * 30)
    report = check_street(tmp_path, fps=2)
    assert "disconnected_sources" in report["failures"]
    assert report["sources"]["A"]["max_interior_gap_s"] == .5
    _tracks(model, names, [a[:2]+b[:2]] * 35)
    assert "B:insufficient_shared_tracks_by_third" in check_street(tmp_path, fps=2)["failures"]
    _tracks(model, names, [names] * 35)
    report = check_street(tmp_path, fps=2, output=tmp_path / "report.json")
    assert json.loads((tmp_path / "report.json").read_text()) == report
    assert report["passed"] and report["quality"]["shared_tracks"] == 35
    assert report["quality"]["shared_by_third"]["B"] == [35, 35, 35]
    _tracks(model, names, [names] * 35, offset=4)
    assert "p95_reprojection_px" in check_street(tmp_path, fps=2)["failures"]


def test_timestamps_override_fps_and_never_join_routes(tmp_path):
    a, b = [f"A/{i}.jpg" for i in range(20)], [f"B/{i}.jpg" for i in range(20)]
    model = _component(tmp_path, "0", a+b)
    _tracks(model, a+b, [a+b] * 30)
    assert "A:unknown_timing" in check_street(tmp_path)["failures"]
    (tmp_path / "extraction.json").write_text(json.dumps([
        {"prefix": "A", "adaptive": True, "nominal_fps": 4},
        {"prefix": "B", "adaptive": False, "nominal_fps": 3.75}]))
    result = check_street(tmp_path, fps=4)
    assert "A:unknown_timing" in result["failures"]
    assert result["sources"]["B"]["fps"] == 3.75
    ts = {n: i/4 + (100 if n.startswith("B") else 0) for i, n in enumerate(a+b)}
    (tmp_path / "timestamps.json").write_text(json.dumps(ts))
    assert check_street(tmp_path, fps=4)["passed"]
    ts[a[-1]] += 8
    (tmp_path / "timestamps.json").write_text(json.dumps(ts))
    assert check_street(tmp_path, fps=4)["failures"] == ["A:max_interior_gap_s"]
    (tmp_path / "holdout.json").write_text(json.dumps({"test": [a[3]], "buffer": [a[5]]}))
    assert check_street(tmp_path)["leaked_images"] == [a[3], a[5]]


def test_stationary_repeats_and_single_source_do_not_go_green(tmp_path):
    model = _component(tmp_path, "0", [f"{s}/{i}.jpg" for s in "AB" for i in range(60)])
    assert len(sample_routes(read_cameras(model))) == 2
    scores = street_score({"count": np.array([120, 120, 120]), "source_count": np.array([1, 2, 2]),
                           "angle_deg": np.array([20., 0., 15.])})
    assert scores[0] < .5 and scores[1] < .5 and scores[2] == 1.


def test_angular_measurement_counts_views_once():
    from backend.street.gate import _pair_angles
    from collections import defaultdict

    by_id = {0: ("A", 0), 1: ("B", 0), 2: ("A", 0)}
    centres = {0: np.array([0., 1., 0.]), 1: np.array([1., 0., 0.]), 2: np.array([1., 0., 0.])}
    angles = defaultdict(list)
    _pair_angles(np.zeros(3), [0, 0, 0, 1, 2], by_id, centres, angles)
    assert angles[("A", "B")][0] == pytest.approx(45.)


def test_missing_endpoints_are_independent_of_registration_rate(tmp_path):
    images = [f"A/{i}.jpg" for i in range(120)]
    model = _component(tmp_path, "0", images[5:-5])
    _tracks(model, images[5:-5], [images[5:-5]] * 3)
    for name in images[:5]+images[-5:]:
        (tmp_path / "images" / name).touch()
    report = check_street(tmp_path, fps=4, min_sources=1)
    assert report["sources"]["A"]["ratio"] > .9
    assert report["failures"] == ["A:start_gap_s", "A:end_gap_s"]


def test_ply_replacement_invalidates_manifest(tmp_path):
    model = _component(tmp_path, "0", ["a.jpg"])
    ply = write_splat(tmp_path / "splat.ply")
    identity = training_identity(ply, model, tmp_path)
    (tmp_path / "manifest.json").write_text(json.dumps({"training_identity": identity}))
    ply.write_bytes(b"different")
    with pytest.raises(DetectError):
        detect(str(tmp_path))


def test_coverage_views_use_measured_time_only(tmp_path):
    from backend.coverage.runner import _recorded_times, view_records
    model = _component(tmp_path / "train_dataset", "0", ["A/12.jpg", "B/34.jpg"])
    (tmp_path / "dataset").mkdir()
    (tmp_path / "dataset/timestamps.json").write_text(json.dumps({"B/34.jpg": 8.375}))
    cams = read_cameras(model)
    views = view_records(cams, [{"score": .6, "weak": .1}]*2, [False]*2, _recorded_times(model, cams.names))
    assert views[0]["source"] == "A" and views[0]["timestamp_s"] is None
    assert views[1]["source"] == "B" and views[1]["timestamp_s"] == 8.375
