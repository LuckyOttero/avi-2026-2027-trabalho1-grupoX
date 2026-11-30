"""
Testes da avaliação, com o ground truth de cenas reais do simulador.

Ideia: construir result.json "artificiais" a partir do próprio ground truth
(perfeitos, com simetrias, com erros conhecidos) e verificar que as métricas
dão exatamente o valor esperado.

Correr com:  python -m pytest -v
"""

import copy
import json
import math
from pathlib import Path

import numpy as np
import pytest

from evaluation.ground_truth import load_ground_truth
from evaluation.metrics import (associate_boxes, evaluate_scene, iou_3d,
                                estimated_boxes_in_world)
from saviboxes.geometry import (BoxParams, box_params_to_transform, invert_transform,
                                make_transform, rotation_z)

DATA_DIR = Path(__file__).parent / "data"
SCENES = ["level_4", "level_3_rotated"]

IOU_TOLERANCE = 1e-5        # o OpenCV calcula a interseção em float32
MM_TOLERANCE = 1e-6
DEG_TOLERANCE = 1e-6


# ---------------------------------------------------------------------------
# Ajudas: construir result.json a partir de caixas no referencial do mundo
# ---------------------------------------------------------------------------

def oracle_result(scene):
    """O result.json perfeito: copiado do ground truth."""
    with open(DATA_DIR / scene / "ground_truth.json") as f:
        data = json.load(f)
    return {
        "cameras": [{"image": c["image"], "T_camera0_camera": c["T_camera0_camera"]}
                    for c in data["cameras"]],
        "boxes": [{k: b[k] for k in ("T_camera0_box", "length", "width", "height")}
                  for b in data["boxes"]],
    }


def result_from_world_boxes(base_result, world_boxes, T_world_camera0):
    """Substitui as caixas de um result.json por BoxParams dadas no mundo."""
    T_camera0_world = invert_transform(T_world_camera0)
    result = copy.deepcopy(base_result)
    result["boxes"] = [{
        "T_camera0_box": (T_camera0_world @ box_params_to_transform(b)).tolist(),
        "length": b.length, "width": b.width, "height": b.height,
    } for b in world_boxes]
    return result


@pytest.fixture(params=SCENES)
def scene(request):
    gt = load_ground_truth(DATA_DIR / request.param)
    return request.param, gt, oracle_result(request.param)


def assert_box_errors_zero(row):
    assert row["iou"] == pytest.approx(1.0, abs=IOU_TOLERANCE)
    for key in ("position_mm", "z_mm", "length_mm", "width_mm", "height_mm"):
        assert row[key] == pytest.approx(0.0, abs=MM_TOLERANCE), key
    assert row["yaw_deg"] == pytest.approx(0.0, abs=DEG_TOLERANCE)


# ---------------------------------------------------------------------------
# Testes
# ---------------------------------------------------------------------------

def test_convention_reproduces_ground_truth_fields(scene):
    """T_camera0_box do GT, passado para o mundo, dá os x, y, z, yaw do GT.

    Confirma que geometry.py segue a mesma convenção do simulador.
    """
    _, gt, oracle = scene
    for (est, tilt), true in zip(estimated_boxes_in_world(oracle, gt.T_world_camera0), gt.boxes):
        assert est.x == pytest.approx(true.x, abs=1e-9)
        assert est.y == pytest.approx(true.y, abs=1e-9)
        assert est.z == pytest.approx(true.z, abs=1e-9)
        assert math.degrees(est.yaw) == pytest.approx(math.degrees(true.yaw), abs=1e-6)
        assert tilt == pytest.approx(0.0, abs=1e-6)


def test_oracle_has_zero_error(scene):
    _, gt, oracle = scene
    evaluation = evaluate_scene(oracle, gt)
    assert evaluation["summary"]["mean_iou"] == pytest.approx(1.0, abs=IOU_TOLERANCE)
    for row in evaluation["boxes"]:
        assert_box_errors_zero(row)
    for row in evaluation["cameras"]:
        assert row["translation_mm"] == pytest.approx(0.0, abs=MM_TOLERANCE)
        assert row["rotation_deg"] == pytest.approx(0.0, abs=DEG_TOLERANCE)


@pytest.mark.parametrize("k", [1, 2, 3])
def test_symmetric_versions_have_zero_error(scene, k):
    """Rodar k·90° em torno de z (trocando length/width se k é ímpar) é a mesma caixa."""
    _, gt, oracle = scene
    swapped = [BoxParams(b.x, b.y, b.z, b.yaw + k * math.pi / 2,
                         b.width if k % 2 else b.length,
                         b.length if k % 2 else b.width, b.height) for b in gt.boxes]
    evaluation = evaluate_scene(result_from_world_boxes(oracle, swapped, gt.T_world_camera0), gt)
    for row in evaluation["boxes"]:
        assert_box_errors_zero(row)
        assert row["symmetry_k"] == k


def test_order_of_boxes_does_not_matter(scene):
    _, gt, oracle = scene
    shuffled = copy.deepcopy(oracle)
    shuffled["boxes"] = shuffled["boxes"][::-1]
    evaluation = evaluate_scene(shuffled, gt)
    n = len(gt.boxes)
    for row in evaluation["boxes"]:
        assert row["est_index"] == n - 1 - row["gt_index"]
        assert_box_errors_zero(row)


def test_shift_along_length_gives_known_iou(scene):
    """Deslocar d ao longo do comprimento: IoU = (L - d) / (L + d), erro de posição = d."""
    _, gt, oracle = scene
    d = 0.01
    shifted = [BoxParams(b.x + d * math.cos(b.yaw), b.y + d * math.sin(b.yaw), b.z, b.yaw,
                         b.length, b.width, b.height) for b in gt.boxes]
    evaluation = evaluate_scene(result_from_world_boxes(oracle, shifted, gt.T_world_camera0), gt)
    for row, b in zip(evaluation["boxes"], gt.boxes):
        assert row["iou"] == pytest.approx((b.length - d) / (b.length + d), abs=IOU_TOLERANCE)
        assert row["position_mm"] == pytest.approx(d * 1000, abs=1e-6)


def test_yaw_and_dimension_errors_have_sign(scene):
    _, gt, oracle = scene
    yaw_error_deg, length_error, height_error = 7.0, 0.004, -0.003
    modified = [BoxParams(b.x, b.y, b.z, b.yaw + math.radians(yaw_error_deg),
                          b.length + length_error, b.width, b.height + height_error)
                for b in gt.boxes]
    evaluation = evaluate_scene(result_from_world_boxes(oracle, modified, gt.T_world_camera0), gt)
    for row in evaluation["boxes"]:
        assert row["yaw_deg"] == pytest.approx(yaw_error_deg, abs=1e-6)
        assert row["length_mm"] == pytest.approx(length_error * 1000, abs=1e-6)
        assert row["height_mm"] == pytest.approx(height_error * 1000, abs=1e-6)
        # Mudar a altura move o centro (a base fica no mesmo sítio): erro de z = 0.
        assert row["z_mm"] == pytest.approx(0.0, abs=1e-6)


def test_missing_box_counts_as_zero_iou(scene):
    _, gt, oracle = scene
    partial = copy.deepcopy(oracle)
    partial["boxes"] = partial["boxes"][1:]
    evaluation = evaluate_scene(partial, gt)
    n = len(gt.boxes)
    assert evaluation["summary"]["mean_iou"] == pytest.approx((n - 1) / n, abs=IOU_TOLERANCE)
    missing = [row for row in evaluation["boxes"] if row["est_index"] is None]
    assert len(missing) == 1 and missing[0]["iou"] == 0.0


def test_camera_errors_are_measured(scene):
    _, gt, oracle = scene
    angle_deg, shift_m = 2.0, 0.005
    perturbed = copy.deepcopy(oracle)
    camera = perturbed["cameras"][1]
    T = np.array(camera["T_camera0_camera"])
    # Pequena rotação em torno do z da própria câmara + translação ao longo do seu x.
    delta = make_transform(rotation_z(math.radians(angle_deg)), [shift_m, 0, 0])
    camera["T_camera0_camera"] = (T @ delta).tolist()
    rows = {r["image"]: r for r in evaluate_scene(perturbed, gt)["cameras"]}
    assert rows[camera["image"]]["rotation_deg"] == pytest.approx(angle_deg, abs=1e-6)
    assert rows[camera["image"]]["translation_mm"] == pytest.approx(shift_m * 1000, abs=1e-6)


def test_iou_edge_cases():
    a = BoxParams(0, 0, 0, 0, 0.2, 0.1, 0.1)
    far = BoxParams(1, 0, 0, 0, 0.2, 0.1, 0.1)
    stacked = BoxParams(0, 0, 0.1, 0, 0.2, 0.1, 0.1)          # em cima de `a`, só se tocam
    rotated = BoxParams(0, 0, 0, math.pi / 2, 0.1, 0.2, 0.1)    # a mesma caixa, rodada 90°
    half_height = BoxParams(0, 0, 0, 0, 0.2, 0.1, 0.05)
    assert iou_3d(a, far) == 0.0
    assert iou_3d(a, stacked) == 0.0
    assert iou_3d(a, rotated) == pytest.approx(1.0, abs=IOU_TOLERANCE)
    assert iou_3d(a, half_height) == pytest.approx(0.5, abs=IOU_TOLERANCE)


def test_association_prefers_global_optimum():
    """Caso em que a associação gulosa falha.

    O par com maior IoU é est0-gt0 (0.60). Um método guloso escolhia-o primeiro
    e ficava com est1-gt1 (0.03): total 0.63. O húngaro escolhe est0-gt1 (0.48)
    + est1-gt0 (0.48): total 0.96, que é a associação certa.
    """
    gt0 = BoxParams(0.00, 0, 0, 0, 0.2, 0.2, 0.1)
    gt1 = BoxParams(0.12, 0, 0, 0, 0.2, 0.2, 0.1)
    est0 = BoxParams(0.05, 0, 0, 0, 0.2, 0.2, 0.1)
    est1 = BoxParams(-0.07, 0, 0, 0, 0.2, 0.2, 0.1)
    assert iou_3d(est0, gt0) > iou_3d(est0, gt1)     # o guloso cairia na armadilha
    pairs = dict(associate_boxes([est0, est1], [gt0, gt1]))
    assert pairs == {0: 1, 1: 0}
