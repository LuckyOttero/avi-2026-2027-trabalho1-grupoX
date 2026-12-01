"""
Parte 2 - Segmentação dos objetos sobre a mesa, na nuvem AGREGADA.

  0. Região de interesse: as câmaras estão à volta da mesa e a olhar para ela,
     por isso o ponto mais próximo de todos os eixos óticos fica perto do
     centro da mesa. Só se usam os pontos numa esfera à volta desse ponto. Isto
     tira o chão e as paredes logo à partida e torna tudo o resto mais rápido.
  1. Plano da mesa: RANSAC (segment_plane) na região de interesse. Dos inliers,
     fica o maior grupo do DBSCAN (o tampo; outras superfícies à mesma altura
     ficam de fora) e o plano é reajustado a esse grupo por mínimos quadrados.
  2. Referencial da mesa: origem no centro do tampo, z perpendicular à mesa e
     a apontar para as câmaras (para cima), x ao longo do lado maior do tampo
     (retângulo de área mínima dos pontos do tampo, cv2.minAreaRect).
  3. Recorte: pontos com altura entre min_height e max_height e dentro dos
     limites do tampo.
  4. Clustering euclidiano (DBSCAN); grupos pequenos são ruído.
  5. Cor (Nível 4): se houver menos grupos do que caixas, tenta dividir os
     grupos pela cor, com k-means na cromaticidade (r, g) = (R, G) / (R + G + B),
     que não depende do brilho: o topo e os lados de uma caixa, com iluminação
     diferente, ficam com a mesma cromaticidade. Só se divide se as duas cores
     forem claramente diferentes; caixas da mesma cor (Nível 3) ficam juntas.

A função principal recebe uma nuvem já agregada (segment_point_cloud), para
que a avaliação possa correr exatamente a mesma segmentação sobre a nuvem
agregada com as poses VERDADEIRAS e medir a segmentação sem erros de registo.
"""

import logging
from dataclasses import dataclass, field

import numpy as np

from saviboxes.geometry import invert_transform, make_transform

log = logging.getLogger(__name__)

# Para a cromaticidade: evita dividir por zero em pontos (quase) pretos.
CHROMATICITY_EPS = 1e-6


@dataclass
class SegmentationResult:
    """O que a segmentação passa às etapas de ajuste."""
    T_camera0_table: np.ndarray                         # pose do referencial da mesa na camera0
    table_size: tuple                                   # (comprimento, largura) do tampo, em m
    cloud: object = None                                # nuvem agregada reduzida (open3d), na camera0
    cluster_indices: list = field(default_factory=list)  # [índices em `cloud`] de cada objeto
    clusters: list = field(default_factory=list)        # [np.ndarray (N, 3)] pontos no referencial da mesa
    cluster_colors: list = field(default_factory=list)  # [np.ndarray (N, 3)] RGB em [0, 1]
    color_split: bool = False                           # se a cor foi usada para separar objetos


# ---------------------------------------------------------------------------
# 0. Região de interesse
# ---------------------------------------------------------------------------

def look_at_point(camera_poses, fallback_distance):
    """Ponto mais próximo (mínimos quadrados) de todos os eixos óticos.

    Cada câmara tem centro c e direção d (o seu eixo z). A distância de p à
    reta é ||(I - d dᵀ)(p - c)||; somando os quadrados e derivando:
        Σ (I - d dᵀ) p = Σ (I - d dᵀ) c
    Com uma só câmara (ou eixos paralelos) o sistema é singular e usa-se um
    ponto à frente da camera0.
    """
    A, b = np.zeros((3, 3)), np.zeros(3)
    for T in camera_poses.values():
        center, direction = T[:3, 3], T[:3, 2]
        P = np.eye(3) - np.outer(direction, direction)
        A += P
        b += P @ center
    if len(camera_poses) < 2 or np.linalg.cond(A) > 1e6:
        return np.array([0.0, 0.0, fallback_distance])
    return np.linalg.solve(A, b)


# ---------------------------------------------------------------------------
# 1-2. Plano e referencial da mesa
# ---------------------------------------------------------------------------

def fit_plane_least_squares(points):
    """Plano por SVD: normal = direção de menor variância. Devolve (normal, ponto)."""
    centroid = points.mean(axis=0)
    _, _, Vt = np.linalg.svd(points - centroid, full_matrices=False)
    return Vt[2], centroid


def detect_table(roi_cloud, camera_centers, params):
    """Plano da mesa -> (pontos do tampo, normal a apontar para as câmaras, ponto do plano)."""
    seg = params
    _, inliers = roi_cloud.segment_plane(seg.ransac_distance_threshold, 3, seg.ransac_iterations)
    plane_cloud = roi_cloud.select_by_index(inliers)

    labels = np.array(plane_cloud.cluster_dbscan(seg.table_cluster_eps, seg.table_cluster_min_points))
    if labels.max() < 0:
        raise RuntimeError("Não foi encontrado o tampo da mesa")
    largest = np.bincount(labels[labels >= 0]).argmax()
    table_points = np.asarray(plane_cloud.points)[labels == largest]

    normal, point = fit_plane_least_squares(table_points)
    # As câmaras estão acima da mesa: a normal aponta para o lado delas.
    if np.dot(camera_centers.mean(axis=0) - point, normal) < 0:
        normal = -normal
    return table_points, normal, point


def table_frame(table_points, normal, point):
    """T_camera0_table: origem no centro do tampo, z = normal, x ao longo do lado maior."""
    import cv2
    # Base provisória do plano (u, v), para projetar os pontos em 2D.
    helper = np.array([1.0, 0.0, 0.0]) if abs(normal[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    u = np.cross(normal, helper)
    u /= np.linalg.norm(u)
    v = np.cross(normal, u)
    relative = table_points - point
    points_2d = np.stack([relative @ u, relative @ v], axis=1).astype(np.float32)

    (cx, cy), (w, h), angle_deg = cv2.minAreaRect(points_2d)
    angle = np.radians(angle_deg)
    edge_1 = np.cos(angle) * u + np.sin(angle) * v      # direção do lado com comprimento w
    edge_2 = np.cross(normal, edge_1)                   # direção do lado com comprimento h
    if w >= h:
        x_axis, length, width = edge_1, w, h
    else:
        x_axis, length, width = edge_2, h, w
    y_axis = np.cross(normal, x_axis)
    origin = point + cx * u + cy * v
    R = np.stack([x_axis, y_axis, normal], axis=1)      # colunas = eixos da mesa na camera0
    return make_transform(R, origin), (float(length), float(width))


# ---------------------------------------------------------------------------
# 3-4. Recorte e clustering
# ---------------------------------------------------------------------------

def crop_above_table(points_table, table_size, params):
    """Máscara dos pontos acima da mesa (entre min e max height) e dentro do tampo."""
    half_length = table_size[0] / 2 + params.table_margin
    half_width = table_size[1] / 2 + params.table_margin
    x, y, z = points_table[:, 0], points_table[:, 1], points_table[:, 2]
    return ((z > params.min_height) & (z < params.max_height)
            & (np.abs(x) < half_length) & (np.abs(y) < half_width))


def euclidean_clusters(cloud, indices, params):
    """DBSCAN sobre cloud[indices]; devolve listas de índices (em `cloud`), da maior para a menor."""
    if len(indices) == 0:
        return []
    sub = cloud.select_by_index(indices)
    labels = np.array(sub.cluster_dbscan(params.cluster_eps, params.cluster_min_points))
    clusters = [indices[labels == k] for k in range(labels.max() + 1)]
    clusters = [c for c in clusters if len(c) >= params.min_cluster_points]
    return sorted(clusters, key=len, reverse=True)


# ---------------------------------------------------------------------------
# 5. Separação por cor
# ---------------------------------------------------------------------------

def chromaticity(colors):
    """(r, g) = (R, G) / (R + G + B): cor sem a componente de brilho."""
    total = colors.sum(axis=1, keepdims=True) + CHROMATICITY_EPS
    return (colors / total)[:, :2]


def try_color_split(cloud, indices, params, seed=0):
    """Divide um grupo em dois pela cor, se as cores forem claramente diferentes.

    k-means (k = 2) na cromaticidade. Aceita-se a divisão se os centros
    estiverem a mais de color_min_distance e cada parte tiver pelo menos
    color_min_part_fraction dos pontos. Devolve [parte_a, parte_b] ou None.
    """
    from scipy.cluster.vq import kmeans2
    chroma = chromaticity(np.asarray(cloud.colors)[indices])
    centers, labels = kmeans2(chroma, 2, seed=seed, minit="++")
    sizes = np.bincount(labels, minlength=2)
    if (np.linalg.norm(centers[0] - centers[1]) < params.color_min_distance
            or sizes.min() < params.color_min_part_fraction * len(indices)):
        return None
    return [indices[labels == 0], indices[labels == 1]]


def split_by_color(cloud, clusters, num_boxes, params):
    """Enquanto houver menos grupos do que caixas, tenta dividir o maior grupo pela cor.

    Cada parte é depois reagrupada no espaço (DBSCAN), para tirar pontos
    soltos com a cor errada (ex.: nas fronteiras entre caixas, por causa do
    desalinhamento entre a imagem de cor e a de profundidade).
    """
    pending = sorted(clusters, key=len, reverse=True)
    final, used_color = [], False
    while pending and len(final) + len(pending) < num_boxes:
        largest = pending.pop(0)
        parts = try_color_split(cloud, largest, params)
        if parts is None:
            final.append(largest)           # não se divide: uma cor só
            continue
        used_color = True
        for part in parts:
            pending += euclidean_clusters(cloud, part, params)
        pending.sort(key=len, reverse=True)
    final = sorted(final + pending, key=len, reverse=True)
    return final, used_color


# ---------------------------------------------------------------------------
# Funções principais
# ---------------------------------------------------------------------------

def segment_point_cloud(aggregated_cloud, camera_poses, num_boxes, params):
    """Segmentação de uma nuvem já agregada no referencial da camera0."""
    seg = params.segmentation
    camera_centers = np.array([T[:3, 3] for T in camera_poses.values()])

    # 0. Região de interesse (antes do downsampling: é só uma máscara, é barato)
    center = look_at_point(camera_poses, seg.fallback_lookat_distance)
    points = np.asarray(aggregated_cloud.points)
    roi = np.flatnonzero(np.linalg.norm(points - center, axis=1) < seg.roi_radius)
    cloud = aggregated_cloud.select_by_index(roi).voxel_down_sample(seg.voxel_size)
    log.info("Região de interesse: %d pontos (depois do downsampling)", len(cloud.points))

    # 1-2. Mesa e referencial da mesa
    table_points, normal, plane_point = detect_table(cloud, camera_centers, seg)
    T_camera0_table, table_size = table_frame(table_points, normal, plane_point)
    log.info("Mesa: %.2f x %.2f m (%d pontos no tampo)", *table_size, len(table_points))

    # 3. Recorte, no referencial da mesa
    T_table_camera0 = invert_transform(T_camera0_table)
    points_table = np.asarray(cloud.points) @ T_table_camera0[:3, :3].T + T_table_camera0[:3, 3]
    above = np.flatnonzero(crop_above_table(points_table, table_size, seg))

    # 4. Clustering euclidiano e 5. cor
    clusters = euclidean_clusters(cloud, above, seg)
    color_split = False
    if len(clusters) < num_boxes and seg.use_color:
        clusters, color_split = split_by_color(cloud, clusters, num_boxes, seg)
    log.info("%d grupos (pedidas %d caixas)%s", len(clusters), num_boxes,
             ", separados pela cor" if color_split else "")

    colors = np.asarray(cloud.colors)
    return SegmentationResult(
        T_camera0_table=T_camera0_table, table_size=table_size, cloud=cloud,
        cluster_indices=clusters,
        clusters=[points_table[c] for c in clusters],
        cluster_colors=[colors[c] for c in clusters],
        color_split=color_split)


def segment_objects(scene, camera_poses, num_boxes, params):
    """Interface usada pelo pipeline: agrega as nuvens e segmenta."""
    from saviboxes.registration import aggregate_point_clouds
    aggregated, _ = aggregate_point_clouds(scene, camera_poses)
    return segment_point_cloud(aggregated, camera_poses, num_boxes, params)
