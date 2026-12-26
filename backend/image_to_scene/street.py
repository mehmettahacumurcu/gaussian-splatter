"""A walkable ribbon in the same coordinate system as the trained splats."""
from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

import numpy as np

from backend.compose.plyio import validate_ply
from backend.coverage.colmap import read_cameras
from backend.street.gate import source_name, file_digest


def _unit(v):
    if not np.isfinite(v).all() or np.linalg.norm(v) < 1e-7:
        raise ValueError("Degenerate camera orientation. Supply a valid up vector.")
    return v / np.linalg.norm(v)


def _order(name):
    return [int(v) if v.isdigit() else v for v in re.split(r"(\d+)", name)]


def street_route(model, *, source=None, timestamps=None, up=None, reference=None, width=0.5, fps=None):
    cameras = read_cameras(model)
    groups = sorted({source_name(n) for n in cameras.names})
    source = source or groups[0]
    names = [n for n in cameras.names if source_name(n) == source]
    if len(names) < 2:
        raise ValueError(f"Need two or more cameras from one source. Available: {groups}")
    timing = "recorded" if timestamps is not None else "order-only"
    if fps is not None:
        if timestamps is not None or not np.isfinite(fps) or fps <= 0:
            raise ValueError("Provide a positive frame rate or measured timestamps, not both")
        timestamps = {}
        for n in names:
            frame = re.search(r"(\d+)$", Path(n).stem)
            if not frame:
                raise ValueError(f"No frame number in {n}")
            timestamps[n] = int(frame[1]) / fps
        timing = "nominal"
    if timestamps is None:
        names.sort(key=_order)
    else:
        if not all(n in timestamps for n in names):
            raise ValueError("Missing timestamps for the selected camera route")
        names.sort(key=timestamps.__getitem__)
        times = np.array([timestamps[n] for n in names], dtype=float)
        if not np.isfinite(times).all() or (np.diff(times) <= 0).any():
            raise ValueError("Invalid or duplicate timestamps within the selected source")
    indices = {n: i for i, n in enumerate(cameras.names)}
    ids = [indices[n] for n in names]
    # A change of source must not rotate, shift or rescale the shared splat.
    all_poses = np.linalg.inv(cameras.w2c.astype(float))
    pose = all_poses[ids]
    origin = all_poses[0, :3, 3]
    # Use an independent vertical, never fit a normal to a sloping pavement.
    y = _unit(-np.median(all_poses[:, :3, 1], 0) if up is None else np.array(up, float))
    x = _unit(np.cross(all_poses[0, :3, 2], y))
    rotation = np.array([x, y, np.cross(x, y)])
    all_xyz = (all_poses[:, :3, 3] - origin) @ rotation.T
    xyz = all_xyz[ids]
    steps = np.linalg.norm(np.diff(xyz[:, [0, 2]], axis=0), axis=1)
    median = float(np.median(steps))
    if median <= 1e-8 or not np.isfinite(steps).all():
        raise ValueError("No usable horizontal camera path")
    if np.linalg.norm(np.diff(xyz, axis=0), axis=1).max() > 10 * median:
        raise ValueError("Camera route has a large gap. Export a continuous section.")
    if reference:
        a, b, meters = reference
        if a not in indices or b not in indices:
            raise ValueError("Reference image not found in the model")
        distance = np.linalg.norm(all_xyz[indices[a]] - all_xyz[indices[b]])
        if distance <= 1e-8:
            raise ValueError("Reference endpoints must be distinct")
        scale = float(meters) / distance
    else:
        # Exclude clip boundaries from the uncalibrated navigation scale.
        intervals = []
        for group in groups:
            clip = sorted((n for n in cameras.names if source_name(n) == group), key=_order)
            track = all_xyz[[indices[n] for n in clip]]
            intervals.extend(np.linalg.norm(np.diff(track[:, [0, 2]], axis=0), axis=1))
        scale = 0.3 / np.median([d for d in intervals if d > 1e-8])
    if not np.isfinite([scale, width]).all() or min(scale, width) <= 0:
        raise ValueError("Scale and half width must be finite and positive")
    transform = np.eye(4)
    transform[:3, :3] = scale * rotation
    transform[:3, 3] = -scale * rotation @ origin
    forward = pose[:, :3, 2] @ rotation.T
    yaw = np.unwrap(np.arctan2(-forward[:, 0], -forward[:, 2]))
    pitch = np.arcsin(forward[:, 1].clip(-1, 1))
    route = np.column_stack([xyz * scale, yaw, pitch])
    fov = np.degrees(2 * np.arctan(cameras.sizes[ids, 1] / (2 * cameras.K[ids, 1, 1])))
    return dict(version=1, source=source, sources=groups, names=names, timing=timing,
                timestamps=None if timestamps is None else times.tolist(),
                transform=transform.tolist(), route=route.tolist(),
                vertical="camera-estimate" if up is None else "provided",
                up=y.tolist(), reference=reference, halfWidth=width,
                fov=float(np.median(fov)), length=float(steps.sum() * scale))


def rebuild_index(root):
    """Also works with a static copy of frontend/dist and worlds/."""
    entries = []
    for path in sorted(Path(root).glob("*/output/world/street.json")):
        slug = path.parents[2].name
        if not re.fullmatch(r"[a-zA-Z0-9_-]+", slug) or not path.with_suffix(".ply").is_file():
            continue
        try:
            metadata = json.loads(path.read_text(encoding="utf8"))
            if metadata["version"] == 1:
                entries.append(dict(slug=slug, title=metadata["title"]))
        except (OSError, ValueError, KeyError, TypeError):
            continue
    catalog = Path(root) / "_index" / "output" / "streets.json"
    catalog.parent.mkdir(parents=True, exist_ok=True)
    tmp = catalog.with_suffix(".tmp")
    tmp.write_text(json.dumps(entries, ensure_ascii=False), encoding="utf8")
    tmp.replace(catalog)


def export_street(ply, model, root, slug, title=None, **options):
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", slug):
        raise ValueError("Use letters, numbers, - or _ in the street slug")
    info = street_route(model, **options)
    dest = Path(root) / slug / "output" / "world"
    dest.mkdir(parents=True, exist_ok=True)
    ply = Path(ply)
    info.update(title=title or slug, splats=validate_ply(ply), sha256=file_digest(ply))
    data = json.dumps(info, ensure_ascii=False, allow_nan=False)
    pending = dest / "street.ply.tmp"
    shutil.copyfile(ply, pending)
    pending.replace(dest / "street.ply")
    metadata = dest / "street.json"
    pending = dest / "street.json.tmp"
    pending.write_text(data, encoding="utf8")
    pending.replace(metadata)
    rebuild_index(root)
    return metadata
