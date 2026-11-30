"""
Construção, validação e escrita do result.json.

Formato (enunciado, "O programa a desenvolver"):
    {
      "cameras": [{"image": "000", "T_camera0_camera": 4x4}, ...],
      "boxes":   [{"T_camera0_box": 4x4, "length": m, "width": m, "height": m}, ...]
    }

Garantias que este módulo dá ao main.py:
  - `complete_boxes` devolve SEMPRE exatamente num_boxes caixas;
  - `validate_result_dict` verifica o formato antes de escrever;
  - `write_result_atomic` nunca deixa um ficheiro a meio (escreve para um
    temporário e só depois o troca pelo final, com os.replace, que é atómico).
"""

import json
import math
import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

# Tolerância para aceitar uma matriz como rotação (R^T R = I e det(R) = 1).
ROTATION_TOLERANCE = 1e-4


# ---------------------------------------------------------------------------
# Estruturas de dados do resultado
# ---------------------------------------------------------------------------

@dataclass
class BoxEstimate:
    """Uma caixa estimada, já no formato do result.json."""
    T_camera0_box: np.ndarray
    length: float
    width: float
    height: float
    source: str = "fallback"   # "optimization", "bbox" ou "fallback" (só para log, não vai para o JSON)


@dataclass
class SceneResult:
    """Resultado completo de uma cena."""
    cameras: dict                               # {nome_imagem: T_camera0_camera (4x4)}
    boxes: list = field(default_factory=list)   # [BoxEstimate, ...]


# ---------------------------------------------------------------------------
# Valores de recurso (fallback)
# ---------------------------------------------------------------------------

def fallback_camera_poses(image_names):
    """Todas as câmaras na identidade.

    É a estimativa correta para a camera0 e a "menos má" para as outras quando
    o registo falha. As câmaras não entram no IoU 3D (que é a métrica do dia da
    apresentação), por isso isto só afeta os erros de registo.
    """
    return {name: np.eye(4) for name in image_names}


def fallback_box(index, fallback_params):
    """Caixa provisória número `index`, em frente à camera0.

    Orientação: x da caixa = x da câmara; z da caixa = -y da câmara (para cima,
    porque o y da câmara aponta para baixo); y da caixa = z da câmara (para a
    frente, para ficar um referencial direito: x × y = z).
    """
    R_camera0_box = np.array([[1.0, 0.0, 0.0],
                              [0.0, 0.0, -1.0],
                              [0.0, 1.0, 0.0]])
    p = fallback_params
    lateral_offset = index * p.spacing_m   # caixas lado a lado, ao longo do x da câmara
    T = np.eye(4)
    T[:3, :3] = R_camera0_box
    T[:3, 3] = [lateral_offset, 0.0, p.distance_m]
    return BoxEstimate(T, p.length_m, p.width_m, p.height_m, source="fallback")


def complete_boxes(boxes, num_boxes, fallback_params):
    """Devolve exatamente `num_boxes` caixas.

    - Se houver caixas a mais, fica com as primeiras (o pipeline deve ordená-las
      da mais para a menos fiável).
    - Se houver caixas a menos, junta caixas provisórias. Uma caixa em falta conta
      IoU = 0; uma provisória nunca conta menos do que isso.
    """
    boxes = list(boxes)[:num_boxes]
    while len(boxes) < num_boxes:
        boxes.append(fallback_box(len(boxes), fallback_params))
    return boxes


# ---------------------------------------------------------------------------
# Conversão para dicionário / JSON
# ---------------------------------------------------------------------------

def _matrix_to_list(T):
    return [[float(v) for v in row] for row in np.asarray(T, dtype=float)]


def result_to_dict(result):
    """SceneResult -> dicionário exatamente no formato do enunciado."""
    return {
        "cameras": [
            {"image": name, "T_camera0_camera": _matrix_to_list(T)}
            for name, T in sorted(result.cameras.items())
        ],
        "boxes": [
            {
                "T_camera0_box": _matrix_to_list(box.T_camera0_box),
                "length": float(box.length),
                "width": float(box.width),
                "height": float(box.height),
            }
            for box in result.boxes
        ],
    }


# ---------------------------------------------------------------------------
# Validação
# ---------------------------------------------------------------------------

def _check_transform(matrix, label):
    """Lista de problemas de uma matriz 4x4 que deve ser uma transformação rígida."""
    try:
        T = np.asarray(matrix, dtype=float)
    except (TypeError, ValueError):
        return [f"{label}: não é numérica"]
    if T.shape != (4, 4):
        return [f"{label}: tem forma {T.shape}, devia ser (4, 4)"]
    if not np.all(np.isfinite(T)):
        return [f"{label}: tem NaN ou infinito"]
    problems = []
    if not np.allclose(T[3], [0, 0, 0, 1], atol=ROTATION_TOLERANCE):
        problems.append(f"{label}: a última linha não é [0, 0, 0, 1]")
    R = T[:3, :3]
    if not np.allclose(R.T @ R, np.eye(3), atol=ROTATION_TOLERANCE):
        problems.append(f"{label}: a parte 3x3 não é ortonormada")
    elif abs(np.linalg.det(R) - 1.0) > ROTATION_TOLERANCE:
        problems.append(f"{label}: det(R) != 1 (referencial esquerdo?)")
    return problems


def validate_result_dict(result, num_boxes=None, image_names=None):
    """Devolve a lista de problemas do result.json (lista vazia = válido)."""
    problems = []
    if not isinstance(result, dict):
        return ["o resultado não é um dicionário"]

    cameras = result.get("cameras")
    if not isinstance(cameras, list) or not cameras:
        problems.append("'cameras' tem de ser uma lista não vazia")
        cameras = []
    for i, camera in enumerate(cameras):
        if not isinstance(camera, dict) or "image" not in camera or "T_camera0_camera" not in camera:
            problems.append(f"cameras[{i}]: faltam 'image' ou 'T_camera0_camera'")
            continue
        problems += _check_transform(camera["T_camera0_camera"], f"cameras[{i}]")
    if image_names is not None:
        found = {c.get("image") for c in cameras if isinstance(c, dict)}
        missing = sorted(set(image_names) - found)
        if missing:
            problems.append(f"faltam as câmaras {missing}")

    boxes = result.get("boxes")
    if not isinstance(boxes, list):
        problems.append("'boxes' tem de ser uma lista")
        boxes = []
    if num_boxes is not None and len(boxes) != num_boxes:
        problems.append(f"há {len(boxes)} caixas, deviam ser {num_boxes}")
    for i, box in enumerate(boxes):
        if not isinstance(box, dict) or "T_camera0_box" not in box:
            problems.append(f"boxes[{i}]: falta 'T_camera0_box'")
            continue
        problems += _check_transform(box["T_camera0_box"], f"boxes[{i}]")
        for key in ("length", "width", "height"):
            value = box.get(key)
            if not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                problems.append(f"boxes[{i}].{key} tem de ser um número positivo (é {value!r})")
    return problems


def sanitize_result(result, image_names, num_boxes, fallback_params):
    """Corrige um SceneResult elemento a elemento, para nunca escrever algo inválido.

    Uma câmara inválida passa a identidade e uma caixa inválida passa a caixa
    provisória. Assim, um único valor errado (ex.: NaN numa caixa) não obriga a
    deitar fora o resto do resultado. Devolve (resultado corrigido, avisos).
    """
    warnings = []

    cameras = {}
    for name in sorted(set(image_names) | set(result.cameras)):
        T = result.cameras.get(name)
        problems = _check_transform(T, f"câmara {name}") if T is not None else [f"câmara {name} em falta"]
        if problems:
            warnings += problems
            T = np.eye(4)
        cameras[name] = np.asarray(T, dtype=float)

    boxes = []
    for i, box in enumerate(complete_boxes(result.boxes, num_boxes, fallback_params)):
        problems = _check_transform(box.T_camera0_box, f"caixa {i}")
        dims = (box.length, box.width, box.height)
        if not all(np.isfinite(d) and d > 0 for d in dims):
            problems.append(f"caixa {i}: dimensões inválidas {dims}")
        if problems:
            warnings += problems
            box = fallback_box(i, fallback_params)
        boxes.append(box)

    return SceneResult(cameras=cameras, boxes=boxes), warnings


# ---------------------------------------------------------------------------
# Escrita / leitura
# ---------------------------------------------------------------------------

def write_result_atomic(result_dict, output_path):
    """Escreve o JSON de forma atómica: ou fica o ficheiro antigo, ou o novo completo."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(dir=output_path.parent, prefix=".result_", suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(result_dict, f, indent=2)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, output_path)
    except BaseException:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise


def load_result(path):
    with open(path) as f:
        return json.load(f)
