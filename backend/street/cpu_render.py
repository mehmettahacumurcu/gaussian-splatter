"""Portable reference renderer for SH0–3 PLYs and saved OpenCV poses. No CUDA required."""
import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np
from numba import njit
from scipy.spatial.transform import Rotation
from scipy.special import expit
from skimage.metrics import structural_similarity

from ..compose.plyio import read_ply
from .gate import file_digest


@njit(cache=True)
def _blend(idx, centre, cov, opacity, rgb, width, height):
    """Rasterize each projected ellipse, compositing front to back over black."""
    canvas = np.zeros((height, width, 3), np.float32)
    trans = np.ones((height, width), np.float32)
    for i in idx:
        u, v = centre[i]
        a, b, c = cov[i]
        det = a*c - b*b
        if det <= 0:
            continue
        inv_x, inv_xy, inv_y = c/det, -b/det, a/det
        cutoff = 2*math.log(255*opacity[i])
        dx, dy = math.sqrt(cutoff*a), math.sqrt(cutoff*c)
        left, right = max(0, math.ceil(u-dx)), min(width, math.floor(u+dx)+1)
        top, bottom = max(0, math.ceil(v-dy)), min(height, math.floor(v+dy)+1)
        for y in range(top, bottom):
            py = y-v
            for x in range(left, right):
                t = trans[y, x]
                if t < 1e-4:
                    continue
                px = x-u
                mahal = (px*inv_x + 2*py*inv_xy)*px + py*py*inv_y
                if mahal > cutoff:
                    continue
                alpha = min(.99, opacity[i]*math.exp(-.5*mahal))
                w = t*alpha
                for ch in range(3):
                    canvas[y, x, ch] += w*rgb[i, ch]
                trans[y, x] = t-w
    return canvas, trans


def _colors(dc, rest, direction):
    """Real SH, INRIA ordering. The direction runs from the camera to the centre."""
    x, y, z = direction.T
    xx, yy, zz = x*x, y*y, z*z
    rgb = .5 + .28209479177387814 * dc
    if not rest.shape[1]:
        return np.maximum(rgb, 0.)
    c = .4886025119029199
    sh = [-c*y, c*z, -c*x]
    if rest.shape[1] >= 8:
        sh.extend([1.0925484305920792*x*y, -1.0925484305920792*y*z,
                   .31539156525252005*(2*zz-xx-yy), -1.0925484305920792*x*z,
                   .5462742152960396*(xx-yy)])
    if rest.shape[1] == 15:
        sh.extend([-.5900435899266435*y*(3*xx-yy), 2.890611442640554*x*y*z,
                   -.4570457994644658*y*(4*zz-xx-yy), .3731763325901154*z*(2*zz-3*xx-3*yy),
                   -.4570457994644658*x*(4*zz-xx-yy), 1.445305721320277*z*(xx-yy),
                   -.5900435899266435*x*(xx-3*yy)])
    return np.maximum(rgb + np.einsum("ij,ijk->ik", np.column_stack(sh), rest), 0.)


class Renderer:
    def __init__(self, cloud):
        self.cloud = cloud
        if any(not np.isfinite(arr).all() for arr in vars(cloud).values()):
            raise ValueError("Nonfinite PLY attributes")
        self.opacity = expit(cloud.opacities.reshape(-1))
        # PLY stores w,x,y,z. Each column is a local principal axis in world coordinates.
        rotation = Rotation.from_quat(cloud.quats[:, [1, 2, 3, 0]]).as_matrix()
        self.axes = rotation * np.exp(cloud.log_scales.astype(float))[:, None, :]

    def render(self, w2c, K, width, height):
        R, t = w2c[:3, :3], w2c[:3, 3]
        points = self.cloud.means @ R.T + t
        ids = np.flatnonzero((points[:, 2] > .01) & (self.opacity > 1/255))
        xyz = points[ids]
        z = xyz[:, 2]
        focal = np.array([K[0, 0], K[1, 1]])
        uv = xyz[:, :2]/z[:, None]
        centre = uv*focal + K[:2, 2]
        # J @ R @ R_gaussian @ diag(scale), with a classic 0.3 px² low-pass term.
        axes = R @ self.axes[ids]
        # Clamp only the perspective derivatives to a 15% border on each side.
        # Unbounded derivatives turn off-screen Gaussians near z=0 into full-frame fog.
        size = np.array([width, height])
        slope = np.clip(uv, (-.15*size - K[:2, 2])/focal, (1.15*size - K[:2, 2])/focal)
        jac_axes = (axes[:, :2] - slope[:, :, None]*axes[:, 2:]) * (focal/z[:, None])[:, :, None]
        cov = jac_axes @ jac_axes.transpose(0, 2, 1)
        compact = np.column_stack([cov[:, 0, 0]+.3, cov[:, 0, 1], cov[:, 1, 1]+.3])
        radius = np.sqrt(compact[:, (0, 2)]*2*np.log(self.opacity[ids, None]*255))
        visible = np.flatnonzero(((centre+radius >= 0) & (centre-radius < [width, height])).all(axis=1))
        active = ids[visible]
        direction = xyz[visible] @ R
        direction /= np.linalg.norm(direction, axis=1, keepdims=True)
        rgb = _colors(self.cloud.sh_dc[active], self.cloud.sh_rest[active], direction)
        order = np.argsort(z[visible], kind="stable")
        image, trans = _blend(order, centre[visible], compact[visible], self.opacity[active],
                              rgb, width, height)
        return image.clip(0, 1), 1-trans


def score(ref, pred):
    mse = float(np.mean((ref-pred)**2, dtype=np.float64))
    return {"psnr": -10*math.log10(max(mse, 1e-12)),
            "ssim": float(structural_similarity(ref, pred, channel_axis=2, data_range=1.,
                                                gaussian_weights=True, sigma=1.5, use_sample_covariance=False))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ply", type=Path)
    parser.add_argument("poses", type=Path)
    parser.add_argument("--test", type=Path, required=True)
    parser.add_argument("--common", type=Path, help="Comparison JSON to restrict the rendered views")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cv2.setNumThreads(2)
    report = json.loads(args.poses.read_text(encoding="utf8"))
    names = sorted(report["poses"])
    if args.common:
        names = json.loads(args.common.read_text(encoding="utf8"))["common"]
    if not names:
        parser.error("No localized frames")
    cal = report["calibration"]
    size = (cal["width"], cal["height"])
    K = np.array(report["K_rectified"], dtype=float)
    maps = cv2.initUndistortRectifyMap(np.array(cal["K"], float), np.array(cal["dist"], float),
                                       None, K, size, cv2.CV_32FC1)
    args.output.mkdir(parents=True, exist_ok=True)
    renderer = Renderer(read_ply(args.ply))
    report.update(ply_sha256=file_digest(args.ply), renderer="CPU EWA SH classic", scored=names)
    for name in names:
        if Path(name).anchor or ".." in Path(name).parts:
            raise ValueError("Expected a safe test image name")
        path = args.test / "images" / name
        if file_digest(path) != report["test"][name]:
            raise ValueError(f"Reference changed: {name}")
        pose = report["poses"][name]
        image, alpha = renderer.render(np.array(pose["w2c"]), K, *size)
        ref = cv2.remap(cv2.imread(str(path)), *maps, cv2.INTER_LINEAR)
        dst = args.output / Path(name).with_suffix(".png")
        dst.parent.mkdir(exist_ok=True, parents=True)
        if not cv2.imwrite(str(dst), np.rint(image[..., ::-1]*255).astype(np.uint8)):
            raise OSError(f"Cannot save render: {dst}")
        pose["raw"] = score(ref[..., ::-1].astype(np.float32)/255., image)
        pose["empty_share"] = float(np.mean(alpha < .1))
        print(name, pose["raw"], "empty_share", pose["empty_share"], flush=True)
    report["mean_raw"] = {m: float(np.mean([report["poses"][n]["raw"][m] for n in names]))
                          for m in ("psnr", "ssim")}
    (args.output / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf8")


if __name__ == "__main__":
    main()
