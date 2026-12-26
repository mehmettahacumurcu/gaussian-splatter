import numpy as np
import pytest

pytest.importorskip("numba")
pytest.importorskip("skimage")
from backend.compose.plyio import GaussianCloud
from backend.street.cpu_render import Renderer, _colors, score


K = np.array([[50., 0., 16.], [0., 50., 16.], [0., 0., 1.]])


def _cloud(means, colors, scales):
    n = len(means)
    return GaussianCloud(np.array(means, float), np.log(np.array(scales, float)),
                         np.tile([1., 0., 0., 0.], (n, 1)), np.zeros(n),
                         (np.array(colors) - .5) / .28209479177387814, np.zeros((n, 0, 3)))


def test_front_to_back_and_behind_camera():
    cloud = _cloud([[0, 0, 4], [0, 0, -1], [0, 0, 2]], np.eye(3), [[.1]*3]*3)
    rgb, alpha = Renderer(cloud).render(np.eye(4), K, 32, 32)
    np.testing.assert_allclose(rgb[16, 16], [.25, 0, .50])
    assert alpha[16, 16] == pytest.approx(.75)
    assert score(rgb, rgb)["ssim"] == pytest.approx(1.)


def test_anisotropy_rotates_and_projection_respects_translation():
    cloud = _cloud([[1, 0, 2]], [[1, 1, 1]], [[.2, .01, .01]])
    pose = np.eye(4)
    pose[0, 3] = -1
    _, alpha = Renderer(cloud).render(pose, K, 32, 32)
    assert alpha[16, 20] > .30 and alpha[20, 16] == 0
    cloud.quats[0] = [np.sqrt(.5), 0., 0., np.sqrt(.5)]
    _, alpha = Renderer(cloud).render(pose, K, 32, 32)
    assert alpha[16, 20] == 0 and alpha[20, 16] > .30


def test_linear_sh_looks_along_camera_to_point():
    rest = np.zeros((2, 15, 3))
    rest[:, 1, 0] = 1.
    rgb = _colors(np.zeros((2, 3)), rest, np.array([[0, 0, 1], [0, 0, -1]]))
    np.testing.assert_allclose(rgb[:, 0], [.9886025119029199, .0113974880970801])


def test_extreme_off_screen_derivatives_do_not_occlude_scene():
    cloud = _cloud([[1, 0, .02]], [[1, 1, 1]], [[.001, .001, .1]])
    _, alpha = Renderer(cloud).render(np.eye(4), K, 32, 32)
    assert not alpha.any()
