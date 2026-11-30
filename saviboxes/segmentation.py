"""
Parte 2 - Segmentação na nuvem AGREGADA (POR IMPLEMENTAR).

Plano (enunciado):
  1. Plano da mesa com RANSAC -> referencial da mesa (z perpendicular, para cima);
  2. Manter só os pontos acima da mesa e dentro dos seus limites;
  3. Clustering euclidiano;
  4. Cor dos pontos no Nível 4.
"""

from dataclasses import dataclass, field

import numpy as np


@dataclass
class SegmentationResult:
    """O que a segmentação passa às etapas de ajuste."""
    T_camera0_table: np.ndarray                    # pose do referencial da mesa na camera0
    clusters: list = field(default_factory=list)   # [np.ndarray (N, 3) de pontos no referencial da mesa]
    cluster_colors: list = field(default_factory=list)   # [np.ndarray (N, 3) RGB em [0, 1]], mesma ordem


def segment_objects(scene, camera_poses, num_boxes, params):
    """Isola os pontos dos objetos sobre a mesa e agrupa-os.

    Args:
        scene: Scene
        camera_poses: {nome_imagem: T_camera0_camera}, saída do registo
        num_boxes: número de caixas (conhecido)
        params: Parameters

    Returns:
        SegmentationResult
    """
    raise NotImplementedError("Parte 2 (segmentação) ainda não implementada")
