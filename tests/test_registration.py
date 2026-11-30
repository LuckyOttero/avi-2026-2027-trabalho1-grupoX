"""
Testes do registo.

- Testes unitários com dados sintéticos (rápidos, correm sempre).
- Teste numa cena real do simulador: só corre se a variável de ambiente
  SAVI_SCENES_DIR apontar para a pasta das cenas, por exemplo:
      SAVI_SCENES_DIR=~/SAVI_26-27/Trabalho1/simulator/scenes python -m pytest -v
"""

import os
from pathlib import Path

import numpy as np
import pytest

from saviboxes.geometry import make_transform, rotation_z
from saviboxes.registration import (PairResult, kabsch, loop_closure_error, pixel_index_image,
                                    propagate_poses, ransac_rigid, rotation_angle_deg)


def random_transform(rng):
    """Transformação rígida aleatória (rotação por quaternião unitário)."""
    q = rng.normal(size=4)
    q /= np.linalg.norm(q)
    w, x, y, z = q
    R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                  [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                  [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    return make_transform(R, rng.uniform(-1, 1, 3))


def apply(T, points):
    return points @ T[:3, :3].T + T[:3, 3]


def test_kabsch_recovers_exact_transform():
    rng = np.random.default_rng(0)
    T = random_transform(rng)
    source = rng.uniform(-1, 1, (50, 3))
    assert np.allclose(kabsch(source, apply(T, source)), T, atol=1e-9)


def test_kabsch_never_returns_a_reflection():
    rng = np.random.default_rng(1)
    source = rng.uniform(-1, 1, (20, 3))
    target = source * np.array([1, 1, -1])          # espelho: não há rotação exata
    assert np.linalg.det(kabsch(source, target)[:3, :3]) == pytest.approx(1.0)


def test_ransac_ignores_wrong_matches():
    rng = np.random.default_rng(2)
    T = random_transform(rng)
    source = rng.uniform(-1, 1, (100, 3))
    target = apply(T, source)
    wrong = rng.choice(100, 40, replace=False)      # 40% de associações erradas
    target[wrong] = rng.uniform(-1, 1, (40, 3))
    T_est, inliers = ransac_rigid(source, target, iterations=500, threshold=0.01, rng=rng)
    assert inliers == 60
    assert np.allclose(T_est, T, atol=1e-6)


def test_pixel_index_image_maps_points_to_their_pixel():
    intrinsics = {"width": 64, "height": 48, "fx": 50.0, "fy": 50.0, "cx": 31.5, "cy": 23.5}
    u, v, z = np.array([0, 10, 63]), np.array([0, 20, 47]), np.array([1.0, 2.0, 3.0])
    points = np.stack([(u - intrinsics["cx"]) * z / intrinsics["fx"],
                       (v - intrinsics["cy"]) * z / intrinsics["fy"], z], axis=1)
    index = pixel_index_image(points, intrinsics)
    assert [index[v[k], u[k]] for k in range(3)] == [0, 1, 2]
    assert (index >= 0).sum() == 3


def make_pair(target, source, T):
    return PairResult(target, source, T, 1.0, "test", [], np.eye(6), 0.0)


def test_propagate_poses_chains_transforms_and_closes_loop():
    """Cadeia 0 <- 1 <- 2 com o fecho 2 <- 0 coerente: erro do ciclo = 0."""
    T01 = make_transform(rotation_z(0.3), [1, 0, 0])
    T12 = make_transform(rotation_z(-0.1), [0, 2, 0])
    T20 = np.linalg.inv(T01 @ T12)
    pairs = [make_pair("000", "001", T01), make_pair("001", "002", T12), make_pair("002", "000", T20)]
    poses = propagate_poses(["000", "001", "002"], "000", pairs)
    assert np.allclose(poses["002"], T01 @ T12)
    mm, deg = loop_closure_error(poses, pairs, ["000", "001", "002"])
    assert mm == pytest.approx(0.0, abs=1e-6) and deg == pytest.approx(0.0, abs=1e-6)


def test_propagate_poses_bridges_a_missing_pair_through_the_loop():
    """Sem o par 1 <- 2, a câmara 2 é alcançada pelo fecho do ciclo (2 <- 0), invertido."""
    T01 = make_transform(rotation_z(0.3), [1, 0, 0])
    T02 = make_transform(rotation_z(0.5), [0, 1, 0])
    pairs = [make_pair("000", "001", T01), make_pair("002", "000", np.linalg.inv(T02))]
    poses = propagate_poses(["000", "001", "002"], "000", pairs)
    assert np.allclose(poses["002"], T02)


def test_rotation_angle():
    assert rotation_angle_deg(make_transform(rotation_z(np.radians(30)), [0, 0, 0])) == pytest.approx(30)


# ---------------------------------------------------------------------------
# Cena real (opcional)
# ---------------------------------------------------------------------------

SCENES_DIR = os.environ.get("SAVI_SCENES_DIR")
REAL_SCENE = "level_4_no_noise"
MAX_ERROR_MM = 10.0
MAX_ERROR_DEG = 0.5


@pytest.mark.skipif(not SCENES_DIR or not (Path(SCENES_DIR).expanduser() / REAL_SCENE).is_dir(),
                    reason="defina SAVI_SCENES_DIR para testar numa cena real")
def test_registration_on_real_scene():
    from evaluation.ground_truth import load_ground_truth
    from evaluation.metrics import camera_errors
    from saviboxes.parameters import Parameters
    from saviboxes.registration import register_cameras
    from saviboxes.scene_io import load_scene

    folder = Path(SCENES_DIR).expanduser() / REAL_SCENE
    poses = register_cameras(load_scene(folder), Parameters())
    for row in camera_errors(poses, load_ground_truth(folder)):
        assert row["translation_mm"] < MAX_ERROR_MM, row
        assert row["rotation_deg"] < MAX_ERROR_DEG, row
