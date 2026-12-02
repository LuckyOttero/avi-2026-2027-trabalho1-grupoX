"""
Testes da segmentação com uma cena sintética: tampo de 1.2 x 0.8 m e caixas
amostradas na superfície, escritas no referencial da camera0 de uma cena real
(tests/data/level_4), com as poses verdadeiras das câmaras dessa cena.
"""

from pathlib import Path

import numpy as np
import pytest

o3d = pytest.importorskip("open3d")

from evaluation.ground_truth import load_ground_truth  # noqa: E402
from saviboxes.geometry import BoxParams, box_params_to_transform, invert_transform  # noqa: E402
from saviboxes.parameters import Parameters  # noqa: E402
from saviboxes.segmentation import chromaticity, look_at_point, segment_point_cloud  # noqa: E402

DATA_DIR = Path(__file__).parent / "data"
SPACING = 0.004                       # m, espaçamento da amostragem
TABLE_SIZE = (1.2, 0.8)
TABLE_COLOR = [0.80, 0.85, 0.85]
SIDE_SHADING = 0.6                    # os lados são mais escuros do que o topo
RED, BLUE = [0.72, 0.20, 0.18], [0.18, 0.30, 0.72]


def grid(a, b):
    return np.stack(np.meshgrid(np.arange(-a / 2, a / 2, SPACING),
                                np.arange(-b / 2, b / 2, SPACING)), axis=-1).reshape(-1, 2)


def box_surface(box, color):
    """Pontos do topo e dos 4 lados da caixa (no mundo) e as suas cores."""
    L, W, H = box.length, box.width, box.height
    parts, colors = [], []
    top = grid(L, W)
    parts.append(np.c_[top, np.full(len(top), H / 2)])
    colors.append(np.tile(color, (len(top), 1)))
    for axis, size, other in ((0, L, W), (1, W, L)):
        face = grid(other, H)
        for sign in (-1, 1):
            pts = np.zeros((len(face), 3))
            pts[:, axis] = sign * size / 2
            pts[:, 1 - axis] = face[:, 0]
            pts[:, 2] = face[:, 1]
            parts.append(pts)
            colors.append(np.tile(np.array(color) * SIDE_SHADING, (len(face), 1)))
    local = np.vstack(parts)
    T = box_params_to_transform(box)
    return local @ T[:3, :3].T + T[:3, 3], np.vstack(colors)


def synthetic_scene(boxes_and_colors):
    """Nuvem (open3d, na camera0) com o tampo e as caixas, e as poses das câmaras."""
    gt = load_ground_truth(DATA_DIR / "level_4")
    table = grid(*TABLE_SIZE)
    points = [np.c_[table, np.zeros(len(table))]]
    colors = [np.tile(TABLE_COLOR, (len(table), 1))]
    for k, (box, color) in enumerate(boxes_and_colors):
        p, c = box_surface(box, color)
        # As faces encostadas a outra caixa não são visíveis numa cena real: retira-as.
        hidden = np.zeros(len(p), dtype=bool)
        for other, _ in boxes_and_colors[:k] + boxes_and_colors[k + 1:]:
            T_other = invert_transform(box_params_to_transform(other))
            local = p @ T_other[:3, :3].T + T_other[:3, 3]
            hidden |= np.all(np.abs(local) <= np.array([other.length, other.width, other.height]) / 2 + 1e-6, axis=1)
        points.append(p[~hidden])
        colors.append(c[~hidden])
    T_camera0_world = invert_transform(gt.T_world_camera0)
    world = np.vstack(points)
    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(world @ T_camera0_world[:3, :3].T + T_camera0_world[:3, 3])
    cloud.colors = o3d.utility.Vector3dVector(np.vstack(colors))
    return cloud, gt.cameras, gt.T_world_camera0


def test_look_at_point_is_near_table_center():
    gt = load_ground_truth(DATA_DIR / "level_4")
    p = look_at_point(gt.cameras, 1.2)
    p_world = gt.T_world_camera0[:3, :3] @ p + gt.T_world_camera0[:3, 3]
    assert np.linalg.norm(p_world[:2]) < 0.05        # o simulador aponta para (0, 0, 0.05)


def test_chromaticity_ignores_brightness():
    colors = np.array([RED, np.array(RED) * SIDE_SHADING])
    c = chromaticity(colors)
    assert np.allclose(c[0], c[1], atol=1e-5)


def test_table_frame_matches_world():
    cloud, cameras, T_world_camera0 = synthetic_scene([(BoxParams(0.1, 0.05, 0, 0.3, 0.3, 0.2, 0.15), RED)])
    seg = segment_point_cloud(cloud, cameras, 1, Parameters())
    T_world_table = T_world_camera0 @ seg.T_camera0_table
    assert np.allclose(T_world_table[:3, 2], [0, 0, 1], atol=1e-3)      # z para cima
    assert np.linalg.norm(T_world_table[:3, 3]) < 0.01                  # origem no centro do tampo
    assert abs(abs(T_world_table[0, 0]) - 1) < 1e-3                     # x ao longo do lado de 1.2 m
    assert seg.table_size == pytest.approx(TABLE_SIZE, abs=0.01)


def test_separated_boxes_become_separate_clusters():
    boxes = [(BoxParams(-0.3, 0, 0, 0, 0.2, 0.15, 0.1), RED),
             (BoxParams(0.3, 0.1, 0, 0.5, 0.2, 0.15, 0.12), RED)]
    seg = segment_point_cloud(*synthetic_scene(boxes)[:2], 2, Parameters())
    assert len(seg.cluster_indices) == 2 and not seg.color_split


def test_touching_boxes_of_different_colors_are_split_by_color():
    boxes = [(BoxParams(-0.1, 0, 0, 0, 0.2, 0.2, 0.15), RED),
             (BoxParams(0.1, 0, 0, 0, 0.2, 0.2, 0.15), BLUE)]       # encostadas em x = 0
    seg = segment_point_cloud(*synthetic_scene(boxes)[:2], 2, Parameters())
    assert len(seg.cluster_indices) == 2 and seg.color_split
    # Cada conjunto tem (quase) só uma cor. Na fronteira entre as caixas, o
    # downsampling mistura pontos das duas e cria alguns pontos de cor intermédia.
    for colors in seg.cluster_colors:
        chroma = chromaticity(colors)
        same = np.linalg.norm(chroma - np.median(chroma, axis=0), axis=1) < 0.05
        assert same.mean() > 0.95


def test_touching_boxes_of_same_color_stay_together():
    boxes = [(BoxParams(-0.1, 0, 0, 0, 0.2, 0.2, 0.15), RED),
             (BoxParams(0.1, 0, 0, 0, 0.2, 0.2, 0.15), RED)]
    seg = segment_point_cloud(*synthetic_scene(boxes)[:2], 2, Parameters())
    assert len(seg.cluster_indices) == 1 and not seg.color_split


def test_table_is_found_even_when_the_floor_is_bigger():
    """O chão (0.8 m abaixo) entra na região de interesse; se o chão visível for maior
    do que o tampo, o maior plano é o chão. Tem de se escolher o tampo na mesma."""
    gt = load_ground_truth(DATA_DIR / "level_4")
    table = grid(0.8, 0.6)                                   # tampo pequeno: 0.48 m²
    floor = np.stack(np.meshgrid(np.arange(-0.6, 0.6, SPACING), np.arange(-0.6, 0.6, SPACING)),
                     axis=-1).reshape(-1, 2)                 # ~0.9 m² de chão dentro da esfera
    box_points, box_colors = box_surface(BoxParams(0.05, 0, 0, 0.2, 0.25, 0.2, 0.12), RED)
    world = np.vstack([np.c_[table, np.zeros(len(table))], np.c_[floor, np.full(len(floor), -0.8)], box_points])
    colors = np.vstack([np.tile(TABLE_COLOR, (len(table), 1)), np.tile([0.5, 0.4, 0.3], (len(floor), 1)), box_colors])
    T_camera0_world = invert_transform(gt.T_world_camera0)
    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(world @ T_camera0_world[:3, :3].T + T_camera0_world[:3, 3])
    cloud.colors = o3d.utility.Vector3dVector(colors)
    seg = segment_point_cloud(cloud, gt.cameras, 1, Parameters())
    T_world_table = gt.T_world_camera0 @ seg.T_camera0_table
    assert abs(T_world_table[2, 3]) < 0.01                  # o tampo (z = 0), não o chão (z = -0.8)
    assert len(seg.cluster_indices) == 1
