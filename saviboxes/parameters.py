"""
Todos os parâmetros do pipeline, num só sítio.

Porquê dataclasses?
  - cada parâmetro tem nome, valor por omissão e comentário;
  - o editor completa os nomes (params.registration.voxel_size), por isso um
    erro de escrita dá erro logo, em vez de ler silenciosamente um valor errado;
  - para experimentar outros valores sem mexer no código:
        ./main.py --scene ... --num_boxes 3 --params experiencia.json
    em que o JSON só tem os valores a mudar, por exemplo:
        {"registration": {"voxel_size": 0.005}}

Os valores das Partes 1-3 são estimativas iniciais e vão ser afinados quando
cada parte for implementada.
"""

import json
from dataclasses import asdict, dataclass, field, fields, is_dataclass


@dataclass
class FallbackParams:
    """Caixa provisória, usada quando não há nada melhor (no referencial da camera0).

    Não tem significado físico: serve só para o result.json ser sempre válido
    e ter sempre num_boxes caixas.
    """
    distance_m: float = 1.2       # distância ao longo do eixo ótico (z da câmara)
    spacing_m: float = 0.25       # afastamento lateral entre caixas provisórias
    length_m: float = 0.20
    width_m: float = 0.15
    height_m: float = 0.15


@dataclass
class RegistrationParams:
    """Parte 1 - registo (valores iniciais, a afinar)."""
    voxel_size: float = 0.01                  # m, downsampling antes do ICP
    icp_max_correspondence_distance: float = 0.02   # m


@dataclass
class SegmentationParams:
    """Parte 2 - segmentação (valores iniciais, a afinar)."""
    ransac_distance_threshold: float = 0.01   # m, distância máxima ao plano da mesa
    cluster_eps: float = 0.02                 # m, raio do clustering euclidiano
    cluster_min_points: int = 50


@dataclass
class FittingParams:
    """Parte 3 - ajuste por otimização (valores iniciais, a afinar)."""
    loss: str = "soft_l1"     # loss robusta do least_squares
    f_scale: float = 0.005    # m, resíduo a partir do qual a loss deixa de ser quadrática
    max_nfev: int = 200       # número máximo de avaliações da função objetivo


@dataclass
class Parameters:
    fallback: FallbackParams = field(default_factory=FallbackParams)
    registration: RegistrationParams = field(default_factory=RegistrationParams)
    segmentation: SegmentationParams = field(default_factory=SegmentationParams)
    fitting: FittingParams = field(default_factory=FittingParams)

    def to_dict(self):
        return asdict(self)


def _apply_overrides(obj, overrides, path="params"):
    """Copia os valores de `overrides` (dict) para a dataclass `obj`, recursivamente.

    Uma chave desconhecida dá erro: assim um erro de escrita no JSON não passa
    despercebido.
    """
    valid = {f.name for f in fields(obj)}
    for key, value in overrides.items():
        if key not in valid:
            raise KeyError(f"Parâmetro desconhecido: {path}.{key}")
        current = getattr(obj, key)
        if is_dataclass(current):
            _apply_overrides(current, value, f"{path}.{key}")
        else:
            setattr(obj, key, type(current)(value))


def load_parameters(json_path=None):
    """Valores por omissão, alterados pelos que existirem no JSON (se for dado)."""
    params = Parameters()
    if json_path:
        with open(json_path) as f:
            _apply_overrides(params, json.load(f))
    return params
