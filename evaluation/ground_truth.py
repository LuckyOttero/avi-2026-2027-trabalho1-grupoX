"""
Leitura do ground_truth.json (só para avaliação).

Do ground truth usamos:
  - para cada câmara, T_camera0_camera (para os erros de registo);
  - T_world_camera da camera0, para passar as caixas estimadas (que estão na
    camera0) para o referencial do mundo, que tem origem no centro do tampo
    da mesa e z para cima;
  - para cada caixa, os campos x, y, z, yaw_deg, length, width, height, que já
    estão no referencial do mundo (z = altura da base acima do tampo).
"""

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from saviboxes.geometry import BoxParams

GROUND_TRUTH_FILENAME = "ground_truth.json"
CAMERA0_NAME = "000"


@dataclass
class GroundTruth:
    cameras: dict                       # {nome_imagem: T_camera0_camera}
    T_world_camera0: np.ndarray         # pose da camera0 no mundo
    boxes: list                         # [BoxParams no referencial do mundo]
    box_colors: list = field(default_factory=list)


def has_ground_truth(scene_folder):
    return (Path(scene_folder) / GROUND_TRUTH_FILENAME).exists()


def load_ground_truth(scene_folder):
    with open(Path(scene_folder) / GROUND_TRUTH_FILENAME) as f:
        data = json.load(f)

    cameras = {c["image"]: np.array(c["T_camera0_camera"], dtype=float) for c in data["cameras"]}
    camera0 = next(c for c in data["cameras"] if c["image"] == CAMERA0_NAME)
    T_world_camera0 = np.array(camera0["T_world_camera"], dtype=float)

    boxes = [
        BoxParams(x=b["x"], y=b["y"], z=b["z"], yaw=np.radians(b["yaw_deg"]),
                  length=b["length"], width=b["width"], height=b["height"])
        for b in data["boxes"]
    ]
    colors = [b.get("color") for b in data["boxes"]]
    return GroundTruth(cameras=cameras, T_world_camera0=T_world_camera0,
                       boxes=boxes, box_colors=colors)


def ground_truth_boxes_in_frame(ground_truth, T_camera0_frame):
    """Caixas verdadeiras (BoxParams) num referencial F com z vertical, ex.: o da mesa estimada."""
    from saviboxes.geometry import box_params_to_transform, invert_transform, transform_to_box_params
    T_frame_world = invert_transform(ground_truth.T_world_camera0 @ T_camera0_frame)
    return [transform_to_box_params(T_frame_world @ box_params_to_transform(b), b.length, b.width, b.height)
            for b in ground_truth.boxes]
