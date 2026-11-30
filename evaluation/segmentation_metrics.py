"""
Avaliação da segmentação (Parte 2), como pede o enunciado:

  - as nuvens são juntas com as poses VERDADEIRAS (para não misturar erros de
    registo) e a segmentação corre sobre essa nuvem;
  - cada ponto é marcado como pertencendo à caixa verdadeira que o contém,
    com uma pequena margem por causa do ruído (por omissão 5 mm);
  - cada conjunto da segmentação é associado a uma caixa verdadeira (algoritmo
    húngaro sobre o número de pontos em comum) e calcula-se:
        precisão = pontos do conjunto que pertencem à caixa / pontos do conjunto
        recall   = pontos da caixa que ficaram no conjunto / pontos da caixa
"""

import numpy as np
from scipy.optimize import linear_sum_assignment

from saviboxes.geometry import box_params_to_transform, invert_transform

DEFAULT_MARGIN_M = 0.005
NO_BOX = -1


def ground_truth_boxes_in_camera0(ground_truth):
    """[(T_camera0_box, (length, width, height))] de cada caixa verdadeira."""
    T_camera0_world = invert_transform(ground_truth.T_world_camera0)
    return [(T_camera0_world @ box_params_to_transform(b), (b.length, b.width, b.height))
            for b in ground_truth.boxes]


def label_points_by_ground_truth(points_camera0, ground_truth, margin=DEFAULT_MARGIN_M):
    """Índice da caixa verdadeira que contém cada ponto (NO_BOX se nenhuma)."""
    labels = np.full(len(points_camera0), NO_BOX)
    for j, (T_camera0_box, dims) in enumerate(ground_truth_boxes_in_camera0(ground_truth)):
        T_box_camera0 = invert_transform(T_camera0_box)
        local = points_camera0 @ T_box_camera0[:3, :3].T + T_box_camera0[:3, 3]
        inside = np.all(np.abs(local) <= np.array(dims) / 2 + margin, axis=1)
        labels[inside & (labels == NO_BOX)] = j
    return labels


def segmentation_metrics(segmentation, ground_truth, margin=DEFAULT_MARGIN_M):
    """Precisão e recall de cada caixa verdadeira.

    Args:
        segmentation: saviboxes.segmentation.SegmentationResult (com .cloud e .cluster_indices)
        ground_truth: evaluation.ground_truth.GroundTruth
    """
    labels = label_points_by_ground_truth(np.asarray(segmentation.cloud.points), ground_truth, margin)
    num_gt = len(ground_truth.boxes)
    gt_sizes = np.bincount(labels[labels >= 0], minlength=num_gt)

    # overlap[i, j] = pontos do conjunto i que pertencem à caixa j
    overlap = np.zeros((len(segmentation.cluster_indices), num_gt), dtype=int)
    for i, indices in enumerate(segmentation.cluster_indices):
        segment_labels = labels[indices]
        overlap[i] = np.bincount(segment_labels[segment_labels >= 0], minlength=num_gt)

    matches = {}
    if overlap.size:
        rows, cols = linear_sum_assignment(-overlap)
        matches = {j: i for i, j in zip(rows, cols) if overlap[i, j] > 0}

    rows_out = []
    for j in range(num_gt):
        i = matches.get(j)
        row = {"gt_index": j, "segment": i, "gt_points": int(gt_sizes[j])}
        if i is None:
            row.update({"precision": 0.0, "recall": 0.0, "segment_points": 0})
        else:
            size = len(segmentation.cluster_indices[i])
            row.update({"precision": overlap[i, j] / size,
                        "recall": overlap[i, j] / gt_sizes[j] if gt_sizes[j] else 0.0,
                        "segment_points": size})
        rows_out.append(row)

    return {
        "boxes": rows_out,
        "summary": {
            "num_segments": len(segmentation.cluster_indices),
            "num_gt_boxes": num_gt,
            "color_split": segmentation.color_split,
            "mean_precision": float(np.mean([r["precision"] for r in rows_out])) if rows_out else None,
            "mean_recall": float(np.mean([r["recall"] for r in rows_out])) if rows_out else None,
        },
    }
