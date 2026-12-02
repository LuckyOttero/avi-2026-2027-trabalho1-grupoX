"""
Testes do show_result.py (as partes geométricas; as imagens precisam de uma cena real).
"""

import numpy as np

import show_result
from saviboxes.geometry import make_transform, rotation_z


def test_box_corners_have_the_right_dimensions():
    T = make_transform(rotation_z(np.radians(30)), np.array([0.1, 0.2, 0.3]))
    corners = show_result.box_corners(T, (0.3, 0.2, 0.1))
    edges = [np.linalg.norm(corners[a] - corners[b]) for a, b in show_result.BOX_EDGES]
    assert sorted(np.round(edges, 6)) == sorted([0.3] * 4 + [0.2] * 4 + [0.1] * 4)


def test_view_frame_comes_from_the_boxes():
    """O z da vista é o z das caixas e a origem fica no tampo (base da caixa mais baixa)."""
    up = np.array([0.0, -1.0, 0.0])                     # na camera0, "cima" é -y
    R = np.column_stack([[1.0, 0, 0], [0, 0, 1.0], up])  # x, y, z da caixa
    boxes = [(make_transform(R, np.array([0.0, -0.05, 1.0])), (0.2, 0.2, 0.1)),
             (make_transform(R, np.array([0.3, -0.10, 1.0])), (0.2, 0.2, 0.2))]
    T = show_result.frame_from_boxes(boxes)
    assert np.allclose(T[:3, 2], up)
    heights = [show_result.to_view(show_result.box_corners(Tb, d), T)[:, 2].min() for Tb, d in boxes]
    assert np.allclose(heights, 0.0, atol=1e-9)        # as duas bases estão no tampo


def test_projection_matches_the_pinhole_model():
    intrinsics = {"fx": 500.0, "fy": 500.0, "cx": 320.0, "cy": 240.0}
    uv = show_result.project_points(np.array([[0.1, -0.2, 2.0]]), intrinsics)
    assert np.allclose(uv, [[345.0, 190.0]])
