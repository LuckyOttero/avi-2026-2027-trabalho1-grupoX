"""
Testes do ajuste das caixas (Parte 3), com pontos sintéticos no referencial da mesa:
o topo e os 4 lados de cada caixa (a base nunca se vê), com ruído e alguns outliers.
"""

import math

import numpy as np
import pytest

from evaluation.metrics import iou_3d
from saviboxes.baseline_bbox import obb_to_box_params
from saviboxes.fitting import (FitResult, boxes_per_group, choose_result, distance_to_box_surface,
                               fit_group, penetration_depth, robust_rectangle)
from saviboxes.geometry import BoxParams, box_params_to_transform, invert_transform
from saviboxes.parameters import Parameters

SPACING = 0.005          # m
NOISE = 0.001            # m
OUTLIER_FRACTION = 0.02


def visible_surface(boxes, rng):
    """Pontos do topo e dos lados de cada caixa, sem as partes escondidas por outras caixas."""
    def grid(a, b):
        return np.stack(np.meshgrid(np.arange(-a / 2, a / 2, SPACING),
                                    np.arange(-b / 2, b / 2, SPACING)), axis=-1).reshape(-1, 2)
    all_points = []
    for k, box in enumerate(boxes):
        L, W, H = box.length, box.width, box.height
        parts = [np.c_[grid(L, W), np.full(len(grid(L, W)), H / 2)]]
        for axis, size, other in ((0, L, W), (1, W, L)):
            face = grid(other, H)
            for sign in (-1, 1):
                p = np.zeros((len(face), 3))
                p[:, axis], p[:, 1 - axis], p[:, 2] = sign * size / 2, face[:, 0], face[:, 1]
                parts.append(p)
        T = box_params_to_transform(box)
        points = np.vstack(parts) @ T[:3, :3].T + T[:3, 3]
        hidden = np.zeros(len(points), dtype=bool)
        for other in boxes[:k] + boxes[k + 1:]:
            T_o = invert_transform(box_params_to_transform(other))
            local = points @ T_o[:3, :3].T + T_o[:3, 3]
            hidden |= np.all(np.abs(local) <= np.array([other.length, other.width, other.height]) / 2 + 1e-6, axis=1)
        all_points.append(points[~hidden])
    points = np.vstack(all_points)
    points = points + rng.normal(0, NOISE, points.shape)
    outliers = rng.choice(len(points), int(OUTLIER_FRACTION * len(points)), replace=False)
    points[outliers] += rng.normal(0, 0.03, (len(outliers), 3))      # pontos errados, a ~3 cm
    return points[points[:, 2] > 0.005]                              # como o recorte da segmentação


def best_iou(estimated, true_boxes):
    """IoU de cada caixa verdadeira com a estimada que mais se lhe sobrepõe."""
    return [max(iou_3d(e, t) for e in estimated) for t in true_boxes]


# ---------------------------------------------------------------------------
# Peças do modelo
# ---------------------------------------------------------------------------

def test_distance_ignores_the_bottom_face():
    box = BoxParams(0, 0, 0, 0, 0.4, 0.2, 0.1)
    points = np.array([[0.0, 0.0, 0.1],       # no topo
                       [0.2, 0.0, 0.05],      # num lado
                       [0.0, 0.0, 0.0],       # no centro da base: não conta como face
                       [0.0, 0.0, 0.15]])     # 5 cm acima do topo
    d = distance_to_box_surface(points, box)
    assert d[0] == pytest.approx(0) and d[1] == pytest.approx(0)
    assert d[2] == pytest.approx(0.1)         # o mais perto é o topo (10 cm) ou um lado y (10 cm)
    assert d[3] == pytest.approx(0.05)


def test_penetration_depth():
    a = BoxParams(0, 0, 0, 0, 0.2, 0.2, 0.1)
    assert penetration_depth(a, BoxParams(0.3, 0, 0, 0, 0.2, 0.2, 0.1)) == 0.0          # afastadas
    assert penetration_depth(a, BoxParams(0.2, 0, 0, 0, 0.2, 0.2, 0.1)) == pytest.approx(0, abs=1e-12)  # encostadas
    assert penetration_depth(a, BoxParams(0.19, 0, 0, 0, 0.2, 0.2, 0.1)) == pytest.approx(0.01)
    assert penetration_depth(a, BoxParams(0, 0, 0.09, 0, 0.1, 0.1, 0.1)) == pytest.approx(0.01)   # em z


def test_robust_rectangle_ignores_outliers():
    rng = np.random.default_rng(0)
    xy = rng.uniform([-0.15, -0.05], [0.15, 0.05], (2000, 2))
    xy[:5] = [[0.5, 0.5]] * 5                                         # 5 pontos soltos
    angle = np.radians(30)
    R = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    cx, cy, yaw, length, width = robust_rectangle(xy @ R.T)
    dims = sorted([length, width])
    assert dims == pytest.approx([0.1, 0.3], abs=0.01)


def test_boxes_per_group_gives_extra_boxes_to_the_biggest_group():
    assert boxes_per_group([1000, 2100, 500], 4) == [1, 2, 1]
    assert boxes_per_group([1000, 500], 1) == [1, 0]


def test_choose_result_prefers_boxes_on_the_table():
    points = np.zeros((1, 3))
    stacked = FitResult([BoxParams(0, 0, 0.1, 0, 0.3, 0.2, 0.1)], cost=1.00, initialization="a")
    on_table = FitResult([BoxParams(0, 0, 0.0, 0, 0.3, 0.2, 0.2)], cost=1.03, initialization="b")
    params = Parameters().fitting
    params.min_top_coverage = 0.0        # aqui só interessa a preferência
    assert choose_result([stacked, on_table], points, params) is on_table


def test_choose_result_works_without_noise():
    """Sem ruído os custos são quase zero: uma diferença relativa grande (22%) é um empate na prática."""
    points = np.zeros((8000, 3))
    params = Parameters().fitting
    params.min_top_coverage = 0.0
    stacked = FitResult([BoxParams(0, 0, 0.1, 0, 0.3, 0.2, 0.1)], cost=0.00027, initialization="a")
    on_table = FitResult([BoxParams(0, 0, 0.0, 0, 0.3, 0.2, 0.2)], cost=0.00033, initialization="b")
    assert choose_result([stacked, on_table], points, params) is on_table


def test_choose_result_prefers_balanced_and_less_elongated_boxes_on_ties():
    """Caixas iguais alinhadas: dividir ao meio no comprimento, não ao comprido."""
    points = np.zeros((8000, 3))
    params = Parameters().fitting
    params.min_top_coverage = 0.0
    lengthwise = FitResult([BoxParams(0, 0.05, 0, 0, 0.5, 0.1, 0.15), BoxParams(0, -0.05, 0, 0, 0.5, 0.1, 0.15)],
                           cost=0.00028, initialization="a")
    unbalanced = FitResult([BoxParams(-0.1, 0, 0, 0, 0.3, 0.2, 0.15), BoxParams(0.15, 0, 0, 0, 0.2, 0.2, 0.15)],
                           cost=0.00029, initialization="b")
    halves = FitResult([BoxParams(-0.125, 0, 0, 0, 0.25, 0.2, 0.15), BoxParams(0.125, 0, 0, 0, 0.25, 0.2, 0.15)],
                       cost=0.00032, initialization="c")
    assert choose_result([lengthwise, unbalanced, halves], points, params) is halves


def test_obb_conversion_picks_the_vertical_axis_as_height():
    R = np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0]], float)            # o 1.º eixo da OBB é o z
    box = obb_to_box_params(np.array([0, 0, 0.05]), R, np.array([0.1, 0.3, 0.2]))
    assert box.height == pytest.approx(0.1)
    assert {round(box.length, 3), round(box.width, 3)} == {0.3, 0.2}
    assert box.z == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# Ajuste completo
# ---------------------------------------------------------------------------

CASES = {
    "uma caixa": [BoxParams(0.05, -0.02, 0, math.radians(20), 0.3, 0.2, 0.15)],
    "alturas diferentes": [BoxParams(-0.12, 0, 0, 0, 0.3, 0.2, 0.2), BoxParams(0.11, 0, 0, 0, 0.16, 0.2, 0.1)],
    "rodadas": [BoxParams(-0.12, 0, 0, 0, 0.3, 0.2, 0.15),
                BoxParams(0.1653, 0.0057, 0, math.radians(30), 0.22, 0.16, 0.15)],
    "empilhadas": [BoxParams(0, 0, 0, math.radians(10), 0.32, 0.22, 0.12),
                   BoxParams(0.03, 0.01, 0.12, math.radians(25), 0.18, 0.14, 0.10)],
    "pilha de 3": [BoxParams(0, 0, 0, math.radians(5), 0.3, 0.22, 0.10),
                   BoxParams(0.02, 0.01, 0.10, math.radians(20), 0.2, 0.16, 0.08),
                   BoxParams(0.03, 0, 0.18, math.radians(-10), 0.12, 0.10, 0.07)],
}


@pytest.mark.parametrize("name", CASES)
def test_fit_recovers_boxes(name):
    true_boxes = CASES[name]
    points = visible_surface(true_boxes, np.random.default_rng(1))
    result = fit_group(points, len(true_boxes), Parameters().fitting)
    assert min(best_iou(result.boxes, true_boxes)) > 0.9, name


def test_layer_candidates_find_one_box_per_top():
    """Numa pilha, cada topo visível dá uma caixa, com a base no topo de baixo."""
    from saviboxes.fitting import layer_candidates
    true_boxes = CASES["pilha de 3"]
    points = visible_surface(true_boxes, np.random.default_rng(2))
    (name, boxes), = layer_candidates(points, 3, Parameters().fitting)
    assert name == "layers"
    bases = sorted(round(b.z, 2) for b in boxes)
    assert bases == pytest.approx([0.0, 0.10, 0.18], abs=0.01)
    assert min(best_iou(boxes, true_boxes)) > 0.7


def test_layer_candidates_need_enough_tops():
    """Duas caixas lado a lado com a mesma altura têm um só topo: não há candidato com 2 camadas."""
    from saviboxes.fitting import layer_candidates
    boxes = [BoxParams(-0.1, 0, 0, 0, 0.2, 0.2, 0.15), BoxParams(0.1, 0, 0, 0, 0.2, 0.2, 0.15)]
    points = visible_surface(boxes, np.random.default_rng(3))
    assert layer_candidates(points, 2, Parameters().fitting) == []


# ---------------------------------------------------------------------------
# Cor na função objetivo (Nível 4, abordagem (c))
# ---------------------------------------------------------------------------

def test_color_term_sends_point_to_box_of_its_color():
    """Um ponto na face comum a duas caixas encostadas vai para a caixa da sua cor."""
    from saviboxes.fitting import BoxFittingProblem
    params = Parameters().fitting
    boxes = [BoxParams(-0.1, 0, 0, 0, 0.2, 0.2, 0.1), BoxParams(0.1, 0, 0, 0, 0.2, 0.2, 0.1)]
    point = np.array([[0.0, 0.0, 0.1]])                       # na aresta comum, à mesma distância das duas
    red, blue = [0.65, 0.18], [0.15, 0.25]
    problem = BoxFittingProblem(point, boxes, params, point_chroma=np.array([blue]),
                                box_chroma=np.array([red, blue]))
    D = problem.distance_matrix(boxes)
    assert D[1, 0] < D[0, 0]


def test_match_colors_gives_each_box_its_dominant_color():
    from saviboxes.fitting import match_colors
    boxes = [BoxParams(-0.1, 0, 0, 0, 0.2, 0.2, 0.1), BoxParams(0.1, 0, 0, 0, 0.2, 0.2, 0.1)]
    points = np.array([[-0.1, 0, 0.1], [-0.15, 0.05, 0.1], [0.1, 0, 0.1], [0.12, -0.05, 0.1]])
    chroma = np.array([[0.64, 0.19], [0.66, 0.18], [0.15, 0.25], [0.16, 0.26]])
    centers = np.array([[0.15, 0.25], [0.65, 0.18]])           # ordem trocada de propósito
    assigned = match_colors(points, chroma, boxes, centers)
    assert np.allclose(assigned, [[0.65, 0.18], [0.15, 0.25]])
