"""
Métricas de avaliação (enunciado, Partes 1 e 3):

Câmaras
  - erro de translação (mm): || t_est - t_gt ||
  - erro de rotação (graus): ângulo da rotação R_est^T R_gt

Caixas (no referencial do mundo: origem no centro do tampo, z para cima)
  - IoU 3D: área da interseção dos retângulos vistos de cima
            (cv2.rotatedRectangleIntersection + cv2.contourArea)
            × sobreposição dos intervalos de altura [z, z + height],
            a dividir pelo volume da união;
  - associação estimada <-> verdadeira pelo IoU (algoritmo húngaro);
  - erros de posição (centro), z (base), yaw e dimensões, comparando com a
    versão equivalente da caixa verdadeira (simetrias) com menor erro de yaw.
"""

import math

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from saviboxes.geometry import (BoxParams, rotation_angle_deg, tilt_angle_deg,
                                transform_to_box_params, wrap_angle_deg)

# O OpenCV trabalha em float32: em metros, áreas de ~1e-2 m² perdem precisão.
# Passamos tudo para milímetros só dentro do cálculo da interseção.
METERS_TO_MM = 1000.0

# Na associação, o custo é (1 - IoU) + TIE_BREAK_PER_METER * distância entre centros.
# A distância só serve para desempatar (por exemplo, quando vários IoU são 0):
# 1 m de distância pesa o mesmo que 0.001 de IoU.
TIE_BREAK_PER_METER = 1e-3

# Número de versões equivalentes de uma caixa: rotações de 0, 90, 180 e 270 graus em z.
NUM_SYMMETRIES = 4


# ---------------------------------------------------------------------------
# Câmaras
# ---------------------------------------------------------------------------

def camera_errors(estimated_cameras, ground_truth):
    """Erro de cada câmara do ground truth.

    Args:
        estimated_cameras: {nome_imagem: T_camera0_camera estimada}
        ground_truth: evaluation.ground_truth.GroundTruth

    Returns:
        lista de dicts {image, translation_mm, rotation_deg} (None se a câmara faltar).
    """
    rows = []
    for name, T_gt in sorted(ground_truth.cameras.items()):
        T_est = estimated_cameras.get(name)
        if T_est is None:
            rows.append({"image": name, "translation_mm": None, "rotation_deg": None})
            continue
        rows.append({
            "image": name,
            "translation_mm": float(np.linalg.norm(T_est[:3, 3] - T_gt[:3, 3]) * METERS_TO_MM),
            "rotation_deg": rotation_angle_deg(T_est[:3, :3], T_gt[:3, :3]),
        })
    return rows


# ---------------------------------------------------------------------------
# Caixas: conversão para o mundo
# ---------------------------------------------------------------------------

def estimated_boxes_in_world(result_dict, T_world_camera0):
    """Caixas do result.json -> lista de (BoxParams no mundo, inclinação em graus).

    As caixas estimadas estão na camera0 real (a camera0 é a referência, por
    definição), por isso T_world_box = T_world_camera0 (GT) @ T_camera0_box (estimada)
    é exato e não mistura erros de registo nesta conversão.
    """
    boxes = []
    for box in result_dict["boxes"]:
        T_world_box = T_world_camera0 @ np.array(box["T_camera0_box"], dtype=float)
        params = transform_to_box_params(T_world_box, box["length"], box["width"], box["height"])
        boxes.append((params, tilt_angle_deg(T_world_box)))
    return boxes


# ---------------------------------------------------------------------------
# IoU 3D
# ---------------------------------------------------------------------------

def _rotated_rect_mm(box):
    """Retângulo do OpenCV ((cx, cy), (comprimento, largura), ângulo em graus), em mm."""
    return ((box.x * METERS_TO_MM, box.y * METERS_TO_MM),
            (box.length * METERS_TO_MM, box.width * METERS_TO_MM),
            math.degrees(box.yaw))


def intersection_area_xy(box_a, box_b):
    """Área (m²) da interseção dos dois retângulos vistos de cima."""
    status, points = cv2.rotatedRectangleIntersection(_rotated_rect_mm(box_a), _rotated_rect_mm(box_b))
    if status == cv2.INTERSECT_NONE or points is None or len(points) < 3:
        return 0.0
    # Os vértices podem não vir ordenados: o invólucro convexo ordena-os
    # (a interseção de dois retângulos é sempre convexa).
    hull = cv2.convexHull(points.astype(np.float32))
    return float(cv2.contourArea(hull)) / METERS_TO_MM ** 2


def height_overlap(box_a, box_b):
    """Sobreposição (m) dos intervalos de altura [z, z + height]."""
    bottom = max(box_a.z, box_b.z)
    top = min(box_a.z + box_a.height, box_b.z + box_b.height)
    return max(0.0, top - bottom)


def iou_3d(box_a, box_b):
    """IoU 3D entre duas caixas com z vertical (não depende das simetrias)."""
    intersection = intersection_area_xy(box_a, box_b) * height_overlap(box_a, box_b)
    union = box_a.volume + box_b.volume - intersection
    return intersection / union if union > 0 else 0.0


# ---------------------------------------------------------------------------
# Simetrias e erros de cada caixa
# ---------------------------------------------------------------------------

def symmetric_versions(box):
    """As 4 versões equivalentes da caixa: yaw + k·90°, com length<->width trocados se k for ímpar."""
    versions = []
    for k in range(NUM_SYMMETRIES):
        swap = (k % 2 == 1)
        versions.append(BoxParams(
            x=box.x, y=box.y, z=box.z,
            yaw=box.yaw + k * math.pi / 2,
            length=box.width if swap else box.length,
            width=box.length if swap else box.width,
            height=box.height))
    return versions


def box_errors(estimated, ground_truth_box):
    """Erros de uma caixa estimada em relação à verdadeira (ambas BoxParams no mundo).

    Das 4 versões equivalentes da caixa verdadeira, usa a de menor erro de yaw.
    Os erros de dimensões são calculados contra essa mesma versão, para serem
    coerentes com a orientação escolhida. Os erros com sinal são estimado - verdadeiro.
    """
    best_k, best_yaw_error = 0, None
    versions = symmetric_versions(ground_truth_box)
    for k, version in enumerate(versions):
        yaw_error = wrap_angle_deg(math.degrees(estimated.yaw - version.yaw))
        if best_yaw_error is None or abs(yaw_error) < abs(best_yaw_error):
            best_k, best_yaw_error = k, yaw_error
    gt = versions[best_k]

    return {
        "iou": iou_3d(estimated, ground_truth_box),
        "position_mm": float(np.linalg.norm(estimated.center - gt.center) * METERS_TO_MM),
        "z_mm": (estimated.z - gt.z) * METERS_TO_MM,
        "yaw_deg": best_yaw_error,
        "length_mm": (estimated.length - gt.length) * METERS_TO_MM,
        "width_mm": (estimated.width - gt.width) * METERS_TO_MM,
        "height_mm": (estimated.height - gt.height) * METERS_TO_MM,
        "symmetry_k": best_k,   # 0: igual; 1/3: length<->width trocados; 2: rodada 180°
    }


# ---------------------------------------------------------------------------
# Associação estimada <-> verdadeira
# ---------------------------------------------------------------------------

def associate_boxes(estimated, ground_truth_boxes):
    """Associa caixas estimadas às verdadeiras, maximizando o IoU total.

    Usa o algoritmo húngaro (associação 1 para 1 ótima), e não um "guloso"
    caixa a caixa, que pode dar a uma caixa a correspondência que fazia falta a outra.

    Returns:
        lista de pares (índice_estimada, índice_verdadeira).
    """
    if not estimated or not ground_truth_boxes:
        return []
    cost = np.zeros((len(estimated), len(ground_truth_boxes)))
    for i, est in enumerate(estimated):
        for j, gt in enumerate(ground_truth_boxes):
            distance = np.linalg.norm(est.center - gt.center)
            cost[i, j] = (1.0 - iou_3d(est, gt)) + TIE_BREAK_PER_METER * distance
    rows, cols = linear_sum_assignment(cost)
    return list(zip(rows.tolist(), cols.tolist()))


# ---------------------------------------------------------------------------
# Avaliação de uma cena
# ---------------------------------------------------------------------------

def _mean_abs(values):
    values = [abs(v) for v in values if v is not None]
    return float(np.mean(values)) if values else None


def evaluate_scene(result_dict, ground_truth):
    """Avaliação completa de um result.json contra o ground truth.

    Returns:
        dict com "cameras" (por câmara), "boxes" (por caixa verdadeira) e "summary".
        Uma caixa verdadeira sem caixa estimada associada conta IoU = 0
        (como no dia da apresentação).
    """
    estimated_cameras = {c["image"]: np.array(c["T_camera0_camera"], dtype=float)
                         for c in result_dict["cameras"]}
    cam_rows = camera_errors(estimated_cameras, ground_truth)

    est_with_tilt = estimated_boxes_in_world(result_dict, ground_truth.T_world_camera0)
    est_boxes = [b for b, _ in est_with_tilt]
    matches = dict((j, i) for i, j in associate_boxes(est_boxes, ground_truth.boxes))

    box_rows = []
    for j, gt_box in enumerate(ground_truth.boxes):
        row = {"gt_index": j, "est_index": matches.get(j)}
        if row["est_index"] is None:
            row.update({"iou": 0.0})
        else:
            est_box, tilt = est_with_tilt[row["est_index"]]
            row.update(box_errors(est_box, gt_box))
            row["tilt_deg"] = tilt
        box_rows.append(row)

    def column(rows, key):
        return [r.get(key) for r in rows]

    summary = {
        "num_gt_boxes": len(ground_truth.boxes),
        "num_estimated_boxes": len(est_boxes),
        "num_matched": len(matches),
        "mean_iou": float(np.mean(column(box_rows, "iou"))) if box_rows else None,
        "mean_camera_translation_mm": _mean_abs(column(cam_rows, "translation_mm")),
        "max_camera_translation_mm": max((v for v in column(cam_rows, "translation_mm") if v is not None), default=None),
        "mean_camera_rotation_deg": _mean_abs(column(cam_rows, "rotation_deg")),
        "max_camera_rotation_deg": max((v for v in column(cam_rows, "rotation_deg") if v is not None), default=None),
    }
    for key in ("position_mm", "z_mm", "yaw_deg", "length_mm", "width_mm", "height_mm"):
        summary[f"mean_abs_{key}"] = _mean_abs(column(box_rows, key))

    return {"cameras": cam_rows, "boxes": box_rows, "summary": summary}
