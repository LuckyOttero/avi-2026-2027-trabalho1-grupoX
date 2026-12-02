"""
Todos os parâmetros do pipeline, num só sítio.

Porquê dataclasses?
  - cada parâmetro tem nome, valor por omissão e comentário;
  - o editor completa os nomes (params.registration.voxel_size), por isso um
    erro de escrita dá erro logo, em vez de ler silenciosamente um valor errado;
  - para experimentar outros valores sem mexer no código:
        ./main.py --scene ... --num_boxes 3 --params experiencia.json
    em que o JSON só tem os valores a mudar, por exemplo:
        {"fitting": {"loss": "linear", "f_scale": 0.01}}

Os nomes no JSON são os dos campos das dataclasses abaixo; um nome errado dá
KeyError (ver _apply_overrides). Os valores por omissão são os afinados nas
cenas de desenvolvimento (ver o README).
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
    """Parte 1 - registo. Ver saviboxes/registration.py para o papel de cada parâmetro."""
    # Pré-processamento (todas as distâncias em metros)
    icp_voxel_sizes: tuple = (0.04, 0.02, 0.01)   # escalas do ICP, da mais grosseira para a mais fina
    normal_radius_factor: float = 2.0             # raio das normais = fator × voxel
    normal_max_nn: int = 30
    outlier_nb_neighbors: int = 20                # remoção estatística de outliers
    outlier_std_ratio: float = 2.0
    crop_max_depth: float = 0.0                   # m; 0 = nuvem completa (obrigatório). >0 só para a análise
                                                  # "o que acontece ao ICP sem o fundo?"

    # Estimativa inicial com features 3D (FPFH + RANSAC)
    fpfh_voxel_size: float = 0.05
    fpfh_radius_factor: float = 5.0               # raio do descritor FPFH = fator × voxel
    fpfh_max_nn: int = 100
    fpfh_ransac_trials: int = 5                   # máximo de corridas do RANSAC (candidatos)
    fpfh_ransac_distance_factor: float = 1.5      # limiar de inlier = fator × voxel
    fpfh_ransac_max_iterations: int = 20000
    fpfh_ransac_confidence: float = 0.999

    # Estimativa inicial com features 2D (SIFT + profundidade + RANSAC)
    sift_contrast_threshold: float = 0.02
    sift_ratio_test: float = 0.8                  # teste de rácio de Lowe
    sift_ransac_iterations: int = 2000
    sift_ransac_threshold: float = 0.03           # m, distância 3D para contar como inlier
    sift_min_inliers: int = 6                     # abaixo disto o candidato SIFT é ignorado

    # Refinamento (ICP colorido, multi-escala)
    icp_distance_factor: float = 1.5              # distância máxima de correspondência = fator × voxel
    icp_max_iterations: tuple = (30, 20, 10)      # iterações por escala (mesma ordem de icp_voxel_sizes)
    icp_lambda_geometric: float = 0.99            # ICP colorido: peso da geometria (o resto é a cor).
                                                  # 0.968 (Open3D) enviesa com a cor desalinhada; 0.999 desliza

    # Escolha do melhor candidato e aceitação de um par.
    # Os candidatos são gerados um a um; quando dois, depois do ICP grosseiro,
    # chegam à mesma transformação, não se geram mais (poupa tempo).
    candidates_agreement_mm: float = 20.0
    candidates_agreement_deg: float = 1.0
    score_max_color_difference: float = 0.1       # diferença máxima por canal RGB (0-1) para contar o ponto
    min_pair_score: float = 0.18                  # pares com score menor são rejeitados

    # Combinação dos pares: "pose_graph" (com fecho do ciclo) ou "chain" (só encadear)
    method: str = "pose_graph"
    retry_rejected_from_loop: bool = True         # par rejeitado: nova tentativa a partir do resto do anel
    skip_one_edges: bool = False                  # arestas extra a dois passos (0-2, 1-3, ...) no grafo
                                                  # (testado: +60% de tempo, sem ganho de precisão)
    pose_graph_edge_prune_threshold: float = 0.25
    seed: int = 0                                 # semente do RANSAC (resultados reprodutíveis)


@dataclass
class SegmentationParams:
    """Parte 2 - segmentação. Ver saviboxes/segmentation.py (todas as distâncias em metros)."""
    # Região de interesse: esfera à volta do ponto para onde as câmaras olham
    roi_radius: float = 1.0
    fallback_lookat_distance: float = 1.2         # só com 1 câmara: ponto à frente da camera0
    voxel_size: float = 0.004                     # downsampling da nuvem agregada

    # Plano da mesa
    ransac_distance_threshold: float = 0.01
    ransac_iterations: int = 1000
    table_cluster_eps: float = 0.03               # DBSCAN nos inliers: fica o maior grupo (o tampo)
    table_cluster_min_points: int = 10
    table_candidate_planes: int = 3               # planos extraídos (tampo, chão, topos...) antes de escolher
    table_min_relative_size: float = 0.3          # só os planos com >= 30% dos pontos do maior podem ser o tampo

    # Recorte dos objetos (no referencial da mesa)
    min_height: float = 0.005                     # abaixo disto é a própria mesa (ruído)
    max_height: float = 0.5
    table_margin: float = 0.0                     # >0 alarga, <0 encolhe os limites do tampo

    # Clustering euclidiano dos objetos
    cluster_eps: float = 0.015
    cluster_min_points: int = 10
    min_cluster_points: int = 200                 # grupos mais pequenos são descartados (ruído)

    # Separação por cor (Nível 4): só quando há menos grupos do que caixas
    use_color: bool = True                        # False: só geometria (abordagem (c) do Nível 4)
    color_min_distance: float = 0.08              # distância mínima entre as cores médias (cromaticidade)
    color_min_part_fraction: float = 0.05         # cada parte tem de ter pelo menos esta fração do grupo


@dataclass
class BBoxParams:
    """Parte 3 - método base (bounding box do Open3D)."""
    method: str = "minimal"                       # "minimal" (menor volume) ou "oriented" (PCA; inclina-se mais)
    outlier_nb_neighbors: int = 20                # remoção estatística de outliers antes da caixa
    outlier_std_ratio: float = 2.0


@dataclass
class FittingParams:
    """Parte 3 - ajuste por otimização. Ver saviboxes/fitting.py (distâncias em metros)."""
    voxel_size: float = 0.006                     # downsampling dos pontos de cada grupo
    loss: str = "soft_l1"                         # loss robusta do least_squares
    f_scale: float = 0.005                        # resíduo a partir do qual a loss deixa de ser quadrática
    max_nfev: int = 300                           # avaliações máximas da função objetivo (por arranque)
    tolerance: float = 1e-6                       # ftol e xtol do least_squares (pára quando quase não melhora)
    min_dimension: float = 0.05                   # limites das dimensões de cada caixa
    max_dimension: float = 0.6
    on_table_height: float = 0.02                 # base abaixo disto na estimativa inicial -> caixa assente (z = 0 fixo)
    overlap_weight: float = 0.1                   # peso da penalização de sobreposição (× número de pontos)
    support_weight: float = 0.1                   # peso da penalização de caixa empilhada "a flutuar"
    top_samples_per_side: int = 8                 # amostras no topo de cada caixa (8 x 8) para os resíduos modelo -> dados
    top_evidence_weight: float = 0.1             # peso desses resíduos (relativo aos dos pontos)
    top_evidence_cap: float = 0.05                # m, distância máxima contada por amostra
    kmeans_z_scale: float = 3.0                   # peso do z no k-means da estimativa inicial
    seam_angle_step_deg: float = 7.5              # procura da junta entre caixas: passo do ângulo do corte
    seam_quantiles: int = 19                      # e número de posições do corte (quantis da projeção)
    multi_box_seam_coarsening: int = 2            # com 3+ caixas num grupo: ângulo ×2 e metade das posições
    top_candidates: int = 3                       # estimativas iniciais que chegam a ser otimizadas
    top_height_bin: float = 0.005                 # m, histograma de z para encontrar o topo
    top_height_peak_factor: float = 3.0           # o topo é a camada mais alta com > fator × mediana pontos
    # Desempates entre soluções (ver fitting.choose_result). Cada tolerância é o maior de
    # dois valores: relativa ao custo e absoluta, como "diferença equivalente a um resíduo
    # médio de X mm por ponto". Só a relativa falha sem ruído (custos quase zero).
    on_table_preference: float = 0.05             # custo até 5% pior...
    on_table_preference_mm: float = 1.0           # ...ou até ~1 mm por ponto: prefere caixas assentes
    tie_tolerance: float = 0.01                   # custos a menos de 1%...
    tie_tolerance_mm: float = 0.3                 # ...ou de ~0.3 mm por ponto: empate
    top_coverage_cell: float = 0.01               # m, células para medir quanto do topo de cada caixa tem pontos
    top_coverage_band: float = 0.01               # m, pontos a menos disto da altura do topo contam como topo
    min_top_coverage: float = 0.6                 # topo visível com menos pontos do que isto: caixa "fantasma"
    record_history: bool = False                  # guardar a evolução (para a visualização)
    # Nível 4, abordagem (c): a cor na função objetivo. Resíduo de cada ponto =
    # √(d_geométrica² + (color_weight · d_cor)²), com d_cor a distância entre a
    # cromaticidade do ponto e a cor da caixa. color_weight converte cor em metros:
    # com 0.2, uma diferença de 0.05 de cromaticidade (ruído/sombra) vale 1 cm e a
    # diferença entre duas caixas de cores distintas (≥ 0.3) vale ≥ 6 cm.
    use_color: bool = False
    color_weight: float = 0.2
    color_init_max_distance: float = 0.03         # estimativa inicial: só pontos com cor inequívoca


@dataclass
class Parameters:
    fallback: FallbackParams = field(default_factory=FallbackParams)
    registration: RegistrationParams = field(default_factory=RegistrationParams)
    segmentation: SegmentationParams = field(default_factory=SegmentationParams)
    bbox: BBoxParams = field(default_factory=BBoxParams)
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
