"""Self-contained binary COLMAP checks, also embedded by the Spirula notebook."""
from __future__ import annotations

import hashlib
import itertools
import json
import math
import re
import struct
from collections import defaultdict
from pathlib import Path

import numpy as np


def source_name(name):
    """Spirula puts each input in its own top level folder. Also allow flat A_123.jpg."""
    name = name.replace("\\", "/")
    if "/" in name:
        return name.split("/", 1)[0]
    match = re.fullmatch(r"(.+?)[_-]\d+", Path(name).stem)
    return match[1] if match else "."


def file_digest(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for data in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(data)
    return digest.hexdigest()


def _read_binary(f, fmt):
    layout = struct.Struct("<" + fmt)
    buf = f.read(layout.size)
    if len(buf) != layout.size:
        raise ValueError(f"Incomplete COLMAP record: {f.name}")
    return layout.unpack(buf)


def _images(folder, observations=False):
    records = {}
    with (folder / "images.bin").open("rb") as f:
        size = (folder / "images.bin").stat().st_size
        for _ in range(_read_binary(f, "Q")[0]):
            index, *pose, camera = _read_binary(f, "I7dI")
            name = bytearray()
            while (ch := f.read(1)) != b"\0":
                if not ch or len(name) > 4096:
                    raise ValueError("Invalid COLMAP image name")
                name.extend(ch)
            name = name.decode("utf8").replace("\\", "/")
            n = _read_binary(f, "Q")[0]
            if index in records or f.tell() + n * 24 > size:
                raise ValueError("Duplicate image ID or truncated observation table")
            if observations:
                obs = np.frombuffer(f.read(n * 24), dtype=[("xy", "<f8", 2), ("id", "<i8")])
            else:
                f.seek(n * 24, 1)
                obs = None
            records[index] = (name, camera, pose, obs)
    names = {row[0] for row in records.values()}
    if len(names) != len(records):
        raise ValueError("Duplicate COLMAP image names")
    return records


def training_identity(ply, model, root):
    """Anchor both the trained geometry and its camera data to relocatable paths."""
    ply, model, root = map(Path, (ply, model, root))
    return {
        "ply": ply.relative_to(root).as_posix(), "model": model.relative_to(root).as_posix(),
        "names": sorted(row[0] for row in _images(model).values()),
        "hashes": {key: file_digest(path) for key, path in [
            ("ply", ply), ("images.bin", model / "images.bin"),
            ("cameras.bin", model / "cameras.bin"), ("points3D.bin", model / "points3D.bin")]},
    }


def _camera_table(folder):
    cameras = {}
    with (folder / "cameras.bin").open("rb") as f:
        for _ in range(_read_binary(f, "Q")[0]):
            cid, model, width, height = _read_binary(f, "IiQQ")
            sizes = {0: 3, 1: 4, 2: 4, 3: 5, 4: 8, 5: 8, 6: 12}
            if model not in sizes:
                raise ValueError(f"Unsupported projection model {model}, cannot verify residuals")
            values = _read_binary(f, f"{sizes[model]}d")
            if model in (0, 2, 3):
                values = (values[0], *values)
            if (cid in cameras or min(width, height, *values[:2]) <= 0
                    or not np.isfinite(values).all()):
                raise ValueError(f"Invalid intrinsics: {cid}")
            cameras[cid] = (model, width, height, values)
    return cameras


def _extrinsics(pose):
    w, i, j, k, *t = pose
    if not np.isfinite(pose).all() or abs(np.linalg.norm(pose[:4]) - 1) > 1e-5:
        raise ValueError("Invalid COLMAP pose")
    R = np.array([[1-2*(j*j+k*k), 2*(i*j-w*k), 2*(i*k+w*j)],
                  [2*(i*j+w*k), 1-2*(i*i+k*k), 2*(j*k-w*i)],
                  [2*(i*k-w*j), 2*(j*k+w*i), 1-2*(i*i+j*j)]])
    return R, np.asarray(t)


def _project(cam, pose, xyz):
    model, _, _, params = cam
    fx, fy, cx, cy, *d = params
    R, t = _extrinsics(pose)
    X, Y, Z = (xyz @ R.T + t).T
    if np.any(Z <= 0):
        raise ValueError("Tracked point behind camera")
    x, y = X/Z, Y/Z
    r2 = x*x + y*y
    if model == 5:
        r = np.sqrt(r2)
        theta = np.arctan(r)
        distortion = np.polynomial.polynomial.polyval(theta**2, [1., *d])
        scale = np.divide(theta, r, out=np.ones_like(r), where=r > 0) * distortion
        x, y = x*scale, y*scale
    elif d:
        k1, k2, p1, p2, k3, k4, k5, k6 = d + [0.] * (8 - len(d))
        radial = (1+r2*(k1+r2*(k2+r2*k3))) / (1+r2*(k4+r2*(k5+r2*k6)))
        x, y = (x*radial + 2*p1*x*y + p2*(r2 + 2*x*x),
                y*radial + p1*(r2 + 2*y*y) + 2*p2*x*y)
    return np.column_stack([fx*x + cx, fy*y + cy])


def _pair_angles(xyz, image_ids, by_id, centres, pair_angles):
    """One angle per shared point and pair, irrespective of how many frames saw it."""
    rays = defaultdict(list)
    for iid in sorted(set(image_ids)):
        rays[by_id[iid][0]].append(xyz - centres[iid])
    directions = {}
    for source, vectors in rays.items():
        values = np.asarray(vectors)
        unit = values / np.maximum(np.linalg.norm(values, axis=1, keepdims=True), 1e-12)
        summed = np.sum(unit, axis=0)
        directions[source] = summed / max(np.linalg.norm(summed), 1e-12)
    for pair in itertools.combinations(sorted(directions), 2):
        cosine = np.dot(directions[pair[0]], directions[pair[1]])
        pair_angles[pair].append(math.degrees(math.acos(min(1., max(-1., cosine)))))


def _quality(folder, records, thirds, sources):
    """Check reciprocal COLMAP tracks. Spirula can store zero error for every 3D point."""
    cameras = _camera_table(folder)
    by_id = {i: (source_name(row[0]), thirds[row[0]]) for i, row in records.items()}
    sum_counts = sum(len(r[-1]) for r in records.values())
    centres = {}
    for iid, (_, _, pose, _) in records.items():
        rotation, translation = _extrinsics(pose)
        centres[iid] = -rotation.T @ translation
    pair_angles = defaultdict(list)
    shared = 0
    shared_bins = {s: [0, 0, 0] for s in sources}
    with (folder / "points3D.bin").open("rb") as f:
        count = _read_binary(f, "Q")[0]
        if count > (folder / "points3D.bin").stat().st_size // 51:
            raise ValueError("Invalid COLMAP point count")
        lengths = np.empty(count, dtype=np.int64)
        xyz = np.empty((count, 3))
        reverse = defaultdict(list)
        point_ids = set()
        for p in range(count):
            pid, x, y, z, length = _read_binary(f, "Q3d11xQ")
            if pid in point_ids or not 2 <= length <= sum_counts:
                raise ValueError(f"Invalid COLMAP track: {pid}")
            point_ids.add(pid)
            xyz[p] = x, y, z
            track = _read_binary(f, f"{2*length}I")
            image_ids = track[::2]
            lengths[p] = len(set(image_ids))
            for iid, obs_index in zip(image_ids, track[1::2]):
                if iid not in records:
                    raise ValueError("Unknown image in a track")
                reverse[iid].append((obs_index, pid, p))
            if len(sources) > 1:
                bins = {by_id[i] for i in image_ids}
                clips = sorted({s for s, _ in bins})
                if len(clips) > 1:
                    shared += 1
                    for s, b in bins:
                        shared_bins[s][b] += 1
                    _pair_angles(xyz[p], image_ids, by_id, centres, pair_angles)
    errors = []
    for iid, (_, cid, pose, obs) in records.items():
        if cid not in cameras:
            raise ValueError(f"Unknown camera {cid}")
        rows = np.asarray(reverse.pop(iid, []), dtype=np.int64).reshape(-1, 3)
        idx, pids, indices = rows.T
        if (len(np.unique(idx)) != len(idx) or np.count_nonzero(obs["id"] != -1) != len(idx)
                or np.any(idx >= len(obs))
                or not np.array_equal(obs["id"][idx], pids)):
            raise ValueError(f"Inconsistent tracks in image {iid}")
        projected = _project(cameras[cid], pose, xyz[indices])
        errors.append(np.linalg.norm(projected - obs["xy"][idx], axis=1))
    errors = np.concatenate(errors) if errors else np.array([])
    if not np.isfinite(errors).all():
        raise ValueError("Nonfinite reprojection error")
    return {
        "points": count, "observations": len(errors), "duplicate_views": int(len(errors)-lengths.sum()),
        "resolutions": sorted({f"{w}x{h}" for _, w, h, _ in cameras.values()}),
        "median_track_length": float(np.median(lengths)) if count else None,
        "median_reprojection_px": float(np.median(errors)) if errors.size else None,
        "p95_reprojection_px": float(np.percentile(errors, 95)) if errors.size else None,
        "shared_tracks": shared, "shared_by_third": shared_bins,
        "pairs": [{"sources": list(pair), "tracks": len(angles),
                   "median_angle_deg": float(np.median(angles)),
                   "p90_angle_deg": float(np.percentile(angles, 90)),
                   "tracks_at_least_5deg": int(np.sum(np.asarray(angles) >= 5.))}
                  for pair, angles in sorted(pair_angles.items())],
    }


def _load_metadata(dataset, name, default):
    path = dataset / name
    return json.loads(path.read_text(encoding="utf-8-sig")) if path.exists() else default


def _natural_order(name):
    return [int(s) if s.isdigit() else s for s in re.split(r"(\d+)", name)]


def _timing(names, source, registered, timestamps, extraction, fps):
    times = None
    timing = "unknown"
    if timestamps is not None:
        if any(n not in timestamps for n in names):
            raise ValueError(f"Missing timestamps for {source}")
        names.sort(key=lambda n: float(timestamps[n]))
        times = np.asarray([timestamps[n] for n in names], dtype=float)
        if not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
            raise ValueError(f"Invalid or duplicate timestamps for {source}")
        timing = "timestamps"
    else:
        names.sort(key=_natural_order)
        entry = extraction.get(source, extraction.get("", {}))
        rate = entry.get("nominal_fps") or fps
        if rate is not None and not entry.get("adaptive"):
            if not math.isfinite(rate) or rate <= 0:
                raise ValueError("Expected a positive extracted frame rate")
            times = np.arange(len(names)) / rate
            timing = "nominal_fps"
    indices = [i for i, name in enumerate(names) if name in registered]
    result = {"input": len(names), "registered": len(indices), "ratio": len(indices)/len(names),
              "timing": timing, "missing": [n for n in names if n not in registered],
              "start_gap_s": None, "end_gap_s": None, "max_interior_gap_s": None}
    if timing == "nominal_fps":
        result["fps"] = rate
    if times is not None and indices:
        result.update(start_gap_s=float(times[indices[0]] - times[0]),
                      end_gap_s=float(times[-1] - times[indices[-1]]),
                      max_interior_gap_s=float(np.diff(times[indices]).max(initial=0.)))
    return result


def _cross_route_checks(quality, sources, failures):
    """Require an overlap graph spanning the clips and evidence along each route."""
    if len(sources) < 2:
        return
    linked = {next(iter(sources))}
    for _ in range(len(sources)-1):
        for edge in quality["pairs"]:
            if edge["tracks"] >= 30 and linked.intersection(edge["sources"]):
                linked.update(edge["sources"])
    if len(linked) < len(sources):
        failures.append("disconnected_sources")
    for s in sources:
        if min(quality["shared_by_third"][s]) < 3:
            failures.append(f"{s}:insufficient_shared_tracks_by_third")


def check_street(dataset, *, min_sources=2, fps=None, output=None):
    """Gate the largest single component. Unknown timing never counts as a measured pass."""
    dataset = Path(dataset).absolute()
    if min_sources < 1:
        raise ValueError("min_sources must be positive")
    inputs = {p.relative_to(dataset / "images").as_posix() for p in (dataset / "images").rglob("*")
              if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}}
    if not inputs:
        raise ValueError("No images in dataset/images")
    holds = _load_metadata(dataset, "holdout.json", None)
    reserved, reserved_hashes = [], set()
    if holds is not None:
        if not isinstance(holds, dict) or not holds.get("test"):
            raise ValueError("Expected nonempty holdout.json test list")
        for field in ("test", "buffer"):
            items = holds.get(field, [])
            if not isinstance(items, list) or any(not isinstance(n, str) for n in items):
                raise ValueError(f"Invalid holdout.json {field}")
            reserved.extend(items)
        if "sha256" in holds:
            hashes = holds["sha256"]
            if not isinstance(hashes, dict) or any(not re.fullmatch(r"[a-f0-9]{64}", str(hashes.get(n))) for n in reserved):
                raise ValueError("Missing or invalid SHA-256 for held-out frame")
            reserved_hashes = {hashes[n] for n in reserved}
    withheld = {Path(n.replace("\\", "/")).with_suffix("").as_posix().casefold() for n in reserved}
    leakage = sorted(n for n in inputs if Path(n).with_suffix("").as_posix().casefold() in withheld or
                     any(part.lower().startswith(("eval_", "test_")) or part.lower() in {"eval", "test"}
                         for part in Path(n).parts) or
                     (reserved_hashes and file_digest(dataset / "images" / n) in reserved_hashes))
    failures, warnings = [], []
    if leakage:
        failures.append("holdout_leakage")
    models = {}
    union = set()
    folders = [d for d in (dataset / "sparse").glob("*") if d.is_dir() and d.name.isdigit()]
    for folder in sorted(folders, key=lambda d: int(d.name)):
        names = {row[0] for row in _images(folder).values()}
        if names - inputs:
            failures.append(f"{folder.name}:unknown_images")
        models[folder] = names & inputs
        union.update(models[folder])
    if not models:
        raise ValueError("No binary COLMAP model in dataset/sparse")
    best = max(models, key=lambda m: len(models[m]))
    selected = models[best]
    dominant = len(selected) / max(len(union), 1)
    if dominant < .95:
        failures.append("dominant_component")
    timestamps = _load_metadata(dataset, "timestamps.json", None)
    entries = _load_metadata(dataset, "extraction.json", [])
    if not isinstance(entries, list) or any(not isinstance(row, dict) for row in entries):
        raise ValueError("Expected extraction.json array")
    extraction = {row.get("prefix", "" if len(entries) == 1 else f"input_{i+1:02d}"): row
                  for i, row in enumerate(entries)}
    groups = defaultdict(list)
    for name in sorted(inputs):
        groups[source_name(name)].append(name)
    if len(groups) < min_sources:
        failures.append("too_few_sources")
    sources = {}
    thirds = {}
    records = _images(best, observations=True)
    for s, names in groups.items():
        metrics = _timing(names, s, selected, timestamps, extraction, fps)
        metrics["camera_ids"] = sorted({row[1] for row in records.values() if source_name(row[0]) == s})
        sources[s] = metrics
        thirds.update({n: 3*i // len(names) for i, n in enumerate(names)})
        if metrics["ratio"] < .90:
            failures.append(f"{s}:registration")
        if metrics["timing"] == "nominal_fps":
            warnings.append(f"{s}:estimated_timing")
        if metrics["timing"] == "unknown":
            failures.append(f"{s}:unknown_timing")
        for gap, limit in (("start_gap_s", 1.), ("end_gap_s", 1.), ("max_interior_gap_s", 2.)):
            if metrics[gap] is not None and metrics[gap] > limit:
                failures.append(f"{s}:{gap}")
    quality = {}
    if not (best / "points3D.bin").is_file() or len(selected) != len(records):
        failures.append("unverifiable_tracks")
    else:
        quality = _quality(best, records, thirds, sources)
        if not quality["points"]:
            failures.append("no_tracks")
        else:
            if quality["median_track_length"] < 3:
                failures.append("median_track_length")
            if quality["median_reprojection_px"] > 1.:
                failures.append("median_reprojection_px")
            if quality["p95_reprojection_px"] > 2.5:
                failures.append("p95_reprojection_px")
        _cross_route_checks(quality, sources, failures)
    report = {
        "passed": not failures, "failures": failures, "warnings": warnings,
        "model_path": str(best), "selected_model": best.name,
        "components": {d.name: len(names) for d, names in models.items()},
        "input_images": len(inputs), "registered_union": len(union),
        "registered_images": len(selected), "selected_coverage": len(selected)/len(inputs),
        "dominant_component_share": dominant, "sources": sources,
        "leaked_images": leakage, "quality": quality,
    }
    if output is not None:
        output = Path(output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf8")
    return report
