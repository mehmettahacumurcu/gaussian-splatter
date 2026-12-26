"""Localize a reserved walk against fixed landmarks. Optionally render and score the exported PLY."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree

from ..coverage.detect import detect
from .gate import _images, _natural_order, _read_binary, file_digest


def _image(path):
    photo = cv2.imread(str(path))
    if photo is None:
        raise ValueError(f"Cannot read {path}")
    return photo


def _verify(test, model, train_images):
    manifest = json.loads((test / "holdout.json").read_text(encoding="utf8"))
    names = manifest["test"]
    if not names or len(names) != len(set(names)):
        raise ValueError("Missing or repeated test names")
    blocked = set(names + manifest["buffer"])
    blocked_hashes = {manifest["sha256"][n] for n in blocked}
    for name in names:
        if Path(name).anchor or ".." in Path(name).parts or file_digest(test / "images" / name) != manifest["sha256"][name]:
            raise ValueError(f"Invalid or changed test image: {name}")
    # A test frame can have participated in feature matching even if it failed to register.
    train_names = {row[0] for row in _images(model).values()}
    train_names.update(p.relative_to(train_images).as_posix() for p in train_images.rglob("*")
                       if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"})
    blocked_stems = {Path(name).with_suffix("").as_posix().casefold() for name in blocked}
    for name in train_names:
        if Path(name).anchor or ".." in Path(name).parts:
            raise ValueError("Non-relative training image name")
        if (Path(name).with_suffix("").as_posix().casefold() in blocked_stems
                or file_digest(train_images / name) in blocked_hashes):
            raise ValueError(f"Test/buffer image in reconstruction: {name}")
    return names, {n: manifest["sha256"][n] for n in names}


def _landmarks(model, photos):
    # Index descriptors only at existing 2D observations. No mapping or refinement of the training model.
    xyz = {}
    with (model / "points3D.bin").open("rb") as f:
        for _ in range(_read_binary(f, "Q")[0]):
            pid, x, y, z, count = _read_binary(f, "Q3d11xQ")
            xyz[pid] = (x, y, z)
            f.seek(8 * count, 1)
    sift = cv2.SIFT_create(nfeatures=3500)
    records = sorted(_images(model, True).values(), key=lambda row: _natural_order(row[0]))
    descriptors, positions = [], []
    for i in np.linspace(0, len(records)-1, min(len(records), 64), dtype=int):
        name, _, _, obs = records[i]
        visible = obs[obs["id"] != -1]
        if not len(visible):
            continue
        keys, features = sift.detectAndCompute(cv2.cvtColor(_image(photos / name), cv2.COLOR_BGR2GRAY), None)
        if features is None:
            continue
        # OpenCV pixel centres start at zero, COLMAP's at 0.5.
        dist, nearest = cKDTree(visible["xy"] - .5).query([k.pt for k in keys])
        for j in np.flatnonzero(dist < 2.):
            pid = int(visible["id"][nearest[j]])
            descriptors.append(features[j])
            positions.append(xyz[pid])
    if len(positions) < 16:
        raise ValueError("Insufficient training SIFT features close to observed landmarks")
    matcher = cv2.FlannBasedMatcher(dict(algorithm=1, trees=4), dict(checks=96))
    matcher.add([np.asarray(descriptors, np.float32)])
    matcher.train()
    return sift, matcher, np.asarray(positions)


def _solve(xyz, uv, K):
    if len(xyz) < 15:
        return None
    ok, rotation, translation, inliers = cv2.solvePnPRansac(
        xyz, uv, K, None, iterationsCount=2000, reprojectionError=3., confidence=.999, flags=cv2.SOLVEPNP_EPNP)
    if not ok or inliers is None or len(inliers) < 15:
        return None
    keep = inliers.ravel()
    rotation, translation = cv2.solvePnPRefineLM(xyz[keep], uv[keep], K, None, rotation, translation)
    w2c = np.eye(4)
    w2c[:3, :3] = cv2.Rodrigues(rotation)[0]
    w2c[:3, 3] = translation.ravel()
    projected = cv2.projectPoints(xyz[keep], rotation, translation, K, None)[0][:, 0]
    residual = np.linalg.norm(projected-uv[keep], axis=1)
    if (not np.isfinite(residual).all() or np.median(residual) > 2.
            or np.min(xyz[keep] @ w2c[2, :3] + w2c[2, 3]) <= 0):
        return None
    return {"matches": len(xyz), "inliers": len(keep), "median_error_px": float(np.median(residual)),
            "w2c": w2c.tolist()}


def _pose(index, frame, K):
    sift, matcher, xyz = index
    keys, features = sift.detectAndCompute(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), None)
    if features is None:
        return None
    unique = {}
    for matches in matcher.knnMatch(features, k=8):
        first = matches[0]
        point = tuple(xyz[first.trainIdx])
        other = next((m for m in matches[1:] if tuple(xyz[m.trainIdx]) != point), None)
        if other is not None and first.distance < .75 * other.distance:
            if point not in unique or unique[point].distance > first.distance:
                unique[point] = first
    return _solve(np.asarray(list(unique)), np.asarray([keys[m.queryIdx].pt for m in unique.values()]), K)


def _scorer(ply):
    import lpips
    import torch
    from gsplat import rasterization
    from pytorch_msssim import ssim

    from ..compose.plyio import read_ply
    from ..coverage.compute import splat_tensors

    cloud = read_ply(ply)
    data = splat_tensors(cloud)
    data["colors"] = torch.as_tensor(np.concatenate([cloud.sh_dc[:, None], cloud.sh_rest], axis=1), device="cuda")
    network = lpips.LPIPS(net="alex").cuda().eval()

    @torch.no_grad()
    def score(photo, K, pose):
        h, w = photo.shape[:2]
        Ks = torch.tensor(K, dtype=torch.float32, device="cuda")[None]
        Ks[:, :2, 2] += .5
        view = torch.tensor(pose["w2c"], dtype=torch.float32, device="cuda")[None]
        rgb, _, _ = rasterization(**data, sh_degree=cloud.sh_degree, viewmats=view, Ks=Ks, width=w, height=h)
        pred = rgb.clamp(0., 1.).permute(0, 3, 1, 2)
        ref = torch.tensor(cv2.cvtColor(photo, cv2.COLOR_BGR2RGB), device="cuda").permute(2, 0, 1)[None] / 255.
        return {"psnr": float(-10 * torch.log10((ref - pred).square().mean().clamp_min(1e-12))),
                "ssim": float(ssim(pred, ref, data_range=1.)),
                "lpips": float(network(2*pred - 1, 2*ref - 1).item())}
    return score


def evaluate(test, camera, *, model=None, run=None):
    """Input camera is calibrated independently in OpenCV coordinates for the held-out walk."""
    cv2.setRNGSeed(42)
    ply = None
    if run is not None:
        ply, model = detect(path=str(run))
    train_images = model.parent.parent / "images"
    names, hashes = _verify(test, model, train_images)
    calibration = json.loads(camera.read_text(encoding="utf8"))
    size = (int(calibration["width"]), int(calibration["height"]))
    K, dist = np.asarray(calibration["K"], dtype=float), np.asarray(calibration["dist"], dtype=float)
    rectified, _ = cv2.getOptimalNewCameraMatrix(K, dist, size, 0, size)
    maps = cv2.initUndistortRectifyMap(K, dist, None, rectified, size, cv2.CV_32FC1)
    index = _landmarks(model, train_images)
    scorer = _scorer(ply) if ply is not None else None
    poses, missing = {}, []
    for name in names:
        image = _image(test / "images" / name)
        if image.shape[1::-1] != size:
            raise ValueError(f"Calibration size differs from {name}")
        frame = cv2.remap(image, *maps, cv2.INTER_LINEAR)
        pose = _pose(index, frame, rectified)
        if pose is None:
            missing.append(name)
            continue
        if scorer:
            pose["raw"] = scorer(frame, rectified, pose)
        poses[name] = pose
    return {"test": hashes, "calibration": calibration, "K_rectified": rectified.tolist(),
            "model_hashes": {f: file_digest(model / f) for f in ("images.bin", "cameras.bin", "points3D.bin")},
            "renderer": "gsplat classic" if ply else None,
            "model": str(model), "ply_sha256": file_digest(ply) if ply else None,
            "localized": len(poses), "total": len(names), "missing": missing, "poses": poses}


def compare(a, b):
    if (a["test"] != b["test"] or a["calibration"] != b["calibration"]
            or a.get("K_rectified") != b.get("K_rectified")):
        raise ValueError("Comparison needs identical test images and calibration")
    common = sorted(set(a["poses"]) & set(b["poses"]))
    out = {"common": common, "total": len(a["test"])}
    metrics = set()
    if common and a["ply_sha256"] and b["ply_sha256"]:
        if a.get("renderer") != b.get("renderer"):
            raise ValueError("Use identical renderers to compare PLYs")
        metrics = set.intersection(*(set(r["poses"][n].get("raw", {})) for n in common for r in (a, b)))
        if not {"psnr", "ssim"} <= metrics:
            raise ValueError("Missing raw scores on common frames")
    for label, report in (("A", a), ("AB", b)):
        row = {"localized": report["localized"], "missing": report["missing"]}
        if metrics:
            row["raw_common"] = {key: float(np.mean([report["poses"][n]["raw"][key] for n in common]))
                                 for key in sorted(metrics)}
        out[label] = row
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument("--compare", nargs=2, type=Path, metavar=("A", "AB"))
    choice.add_argument("--model", type=Path, help="Fixed sparse/N, localization only")
    choice.add_argument("--run", type=Path, help="Run folder, score raw PLY using CUDA")
    parser.add_argument("--test", type=Path)
    parser.add_argument("--camera", type=Path)
    args = parser.parse_args()
    if args.compare:
        report = compare(*(json.loads(p.read_text(encoding="utf8")) for p in args.compare))
    else:
        if not args.test or not args.camera:
            parser.error("--test and --camera are required for localization")
        report = evaluate(args.test, args.camera, model=args.model, run=args.run)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf8")
    return 0 if report.get("common", report.get("localized")) else 1


if __name__ == "__main__":
    raise SystemExit(main())
