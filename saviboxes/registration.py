"""
Parte 1 - Registo das câmaras e agregação das nuvens.

Pipeline (para cada par de imagens consecutivas, mais o par última -> primeira):

  1. Pré-processamento de cada nuvem: retirar pontos inválidos, downsampling
     por voxel, remoção estatística de outliers e normais.
  2. Estimativa inicial: vários candidatos para a transformação do par:
       - features 3D: FPFH + RANSAC (Open3D), corrido várias vezes (é aleatório);
       - features 2D: SIFT nas imagens, cada keypoint levado ao seu ponto 3D
         pela nuvem (os pontos projetam-se exatamente nos píxeis), e RANSAC
         com o algoritmo de Kabsch, implementado aqui.
  3. ICP colorido multi-escala (Park et al., 2017) sobre a nuvem COMPLETA
     (com mesa e fundo). Cada candidato é refinado na escala grosseira e
     fica o que tiver maior "score": a fração de pontos com vizinho próximo
     E cor parecida. Só o vencedor é refinado nas escalas finas.
  4. Combinação dos pares:
       - "chain": encadear T_0_1 · T_1_2 · ... (o erro acumula-se);
       - "pose_graph": o par última -> primeira fecha o ciclo e a otimização
         do grafo de poses (Open3D) distribui o erro por todas as câmaras.
     Um par rejeitado é tentado de novo a partir da composição do resto do anel,
     e há arestas extra a dois passos (0-2, 1-3, ...), só com ICP, que dão
     redundância ao grafo.
  5. Agregação: cada nuvem, com a resolução original, é transformada para a
     camera0 e todas são juntas.

Porquê ICP colorido e não ponto-a-plano? Nesta sala há muitas superfícies
planas (chão, paredes, tampo) e o ICP só geométrico pode deslizar ao longo
delas sem que a distância aumente: num par de teste o ponto-a-plano errava a
translação em ~0.8 m com o mesmo fitness da solução certa. A cor tira essa
ambiguidade. Pela mesma razão, os candidatos não são escolhidos pelo fitness
geométrico, mas por um score que exige também cor consistente.

Convenção do Open3D: registration_*(source, target) devolve a transformação
que leva pontos do source para o target, ou seja T_target_source.
"""

import logging
import time
from dataclasses import dataclass, field

import numpy as np

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Estruturas de dados
# ---------------------------------------------------------------------------

@dataclass
class PreparedCloud:
    """Tudo o que se precisa de uma imagem para a registar."""
    name: str
    levels: list                  # nuvens reduzidas, uma por escala do ICP (grosseira -> fina)
    fpfh_cloud: object            # nuvem reduzida para as FPFH
    fpfh: object                  # descritores FPFH (open3d Feature)
    sift_descriptors: object      # np.ndarray (N, 128) ou None
    sift_points: object           # np.ndarray (N, 3): ponto 3D de cada keypoint (NaN se não houver)


@dataclass
class PairResult:
    """Registo de um par: T_target_source leva pontos da câmara source para a target."""
    target: str
    source: str
    T_target_source: np.ndarray
    score: float                  # fitness com consistência de cor, na escala mais fina
    candidate: str                # que estimativa inicial ganhou ("fpfh#k" ou "sift")
    candidate_scores: list        # score de cada candidato, na escala grosseira
    information: np.ndarray       # matriz de informação 6x6, para o grafo de poses
    seconds: float


@dataclass
class RegistrationResult:
    poses: dict                                    # {nome: T_camera0_camera}
    pairs: list = field(default_factory=list)      # [PairResult] dos pares consecutivos (o anel)
    loop_closure_error_mm: float = None            # erro do fecho do ciclo com o encadeamento
    loop_closure_error_deg: float = None
    method: str = ""
    extra_pairs: list = field(default_factory=list)  # [PairResult] a dois passos (só para o grafo)


# ---------------------------------------------------------------------------
# Geometria auxiliar
# ---------------------------------------------------------------------------

def kabsch(source_points, target_points):
    """Transformação rígida T (4x4) que minimiza ||T·source - target|| (mínimos quadrados).

    Algoritmo de Kabsch: centra as duas nuvens, faz a SVD da matriz de
    covariância cruzada e corrige o sinal para obter uma rotação (det = +1)
    e não uma reflexão.
    """
    source_center = source_points.mean(axis=0)
    target_center = target_points.mean(axis=0)
    H = (source_points - source_center).T @ (target_points - target_center)
    U, _, Vt = np.linalg.svd(H)
    D = np.diag([1.0, 1.0, np.sign(np.linalg.det(Vt.T @ U.T))])
    R = Vt.T @ D @ U.T
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = target_center - R @ source_center
    return T


def ransac_rigid(source_points, target_points, iterations, threshold, rng):
    """RANSAC para uma transformação rígida a partir de pares de pontos 3D.

    Em cada iteração: 3 pares ao acaso -> Kabsch -> conta os pares a menos de
    `threshold`. No fim, volta a estimar com todos os inliers do melhor modelo.
    Devolve (T, número de inliers).
    """
    n = len(source_points)
    if n < 3:
        return np.eye(4), 0
    best_inliers = np.zeros(n, dtype=bool)
    for _ in range(iterations):
        sample = rng.choice(n, 3, replace=False)
        T = kabsch(source_points[sample], target_points[sample])
        residuals = np.linalg.norm(source_points @ T[:3, :3].T + T[:3, 3] - target_points, axis=1)
        inliers = residuals < threshold
        if inliers.sum() > best_inliers.sum():
            best_inliers = inliers
    if best_inliers.sum() < 3:
        return np.eye(4), 0
    return kabsch(source_points[best_inliers], target_points[best_inliers]), int(best_inliers.sum())


def rotation_angle_deg(T):
    """Ângulo (graus) da rotação de T."""
    return float(np.degrees(np.arccos(np.clip((np.trace(T[:3, :3]) - 1) / 2, -1, 1))))


# ---------------------------------------------------------------------------
# 1. Pré-processamento
# ---------------------------------------------------------------------------

def pixel_index_image(points, intrinsics):
    """Imagem (altura x largura) com o índice do ponto 3D de cada píxel (-1 se não houver).

    As nuvens do simulador vêm da imagem de profundidade, por isso cada ponto
    projeta-se exatamente no centro de um píxel: u = fx·x/z + cx, v = fy·y/z + cy.
    """
    width, height = int(intrinsics["width"]), int(intrinsics["height"])
    index = -np.ones((height, width), dtype=np.int64)
    z = points[:, 2]
    valid = z > 0
    u = np.round(points[valid, 0] / z[valid] * intrinsics["fx"] + intrinsics["cx"]).astype(int)
    v = np.round(points[valid, 1] / z[valid] * intrinsics["fy"] + intrinsics["cy"]).astype(int)
    inside = (u >= 0) & (u < width) & (v >= 0) & (v < height)
    index[v[inside], u[inside]] = np.flatnonzero(valid)[inside]
    return index


def sift_features_3d(scene, name, points, params):
    """Descritores SIFT da imagem e o ponto 3D (na câmara) de cada keypoint."""
    import cv2
    if not scene.intrinsics:
        return None, None
    gray = cv2.cvtColor(scene.load_rgb(name), cv2.COLOR_BGR2GRAY)
    sift = cv2.SIFT_create(contrastThreshold=params.sift_contrast_threshold)
    keypoints, descriptors = sift.detectAndCompute(gray, None)
    if descriptors is None:
        return None, None

    index = pixel_index_image(points, scene.intrinsics)
    height, width = index.shape
    xyz = np.full((len(keypoints), 3), np.nan)
    for k, keypoint in enumerate(keypoints):
        u, v = int(round(keypoint.pt[0])), int(round(keypoint.pt[1]))
        if 0 <= u < width and 0 <= v < height and index[v, u] >= 0:
            xyz[k] = points[index[v, u]]
    return descriptors, xyz


def prepare_cloud(scene, name, params):
    """Pré-processamento de uma nuvem (passo 1) e cálculo das features (passo 2)."""
    import open3d as o3d
    reg = params.registration
    cloud = scene.load_point_cloud(name)
    cloud.remove_non_finite_points()
    points = np.asarray(cloud.points)          # antes do corte: o SIFT usa todos os píxeis

    if reg.crop_max_depth > 0:
        # Só para a análise: o enunciado exige a nuvem completa no ICP.
        cloud = cloud.select_by_index(np.flatnonzero(points[:, 2] < reg.crop_max_depth))

    # Escala mais fina: downsampling + remoção de outliers (ex.: flying pixels).
    finest = cloud.voxel_down_sample(min(reg.icp_voxel_sizes))
    finest, _ = finest.remove_statistical_outlier(reg.outlier_nb_neighbors, reg.outlier_std_ratio)

    def with_normals(pc, voxel):
        pc.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(
            radius=reg.normal_radius_factor * voxel, max_nn=reg.normal_max_nn))
        return pc

    # As outras escalas são obtidas a partir da mais fina (já sem outliers).
    levels = [with_normals(finest.voxel_down_sample(v) if v != min(reg.icp_voxel_sizes)
                           else finest, v) for v in reg.icp_voxel_sizes]

    fpfh_cloud = with_normals(finest.voxel_down_sample(reg.fpfh_voxel_size), reg.fpfh_voxel_size)
    fpfh = o3d.pipelines.registration.compute_fpfh_feature(
        fpfh_cloud, o3d.geometry.KDTreeSearchParamHybrid(
            radius=reg.fpfh_radius_factor * reg.fpfh_voxel_size, max_nn=reg.fpfh_max_nn))

    try:
        descriptors, xyz = sift_features_3d(scene, name, points, reg)
    except Exception as error:  # noqa: BLE001 - sem imagem, fica só o FPFH
        log.warning("SIFT indisponível para %s: %s", name, error)
        descriptors, xyz = None, None

    return PreparedCloud(name, levels, fpfh_cloud, fpfh, descriptors, xyz)


# ---------------------------------------------------------------------------
# 2. Estimativas iniciais
# ---------------------------------------------------------------------------

def fpfh_candidate(source, target, reg):
    """Uma estimativa T_target_source com FPFH + RANSAC (aleatória: cada chamada dá outra)."""
    import open3d as o3d
    pipelines = o3d.pipelines.registration
    distance = reg.fpfh_ransac_distance_factor * reg.fpfh_voxel_size
    result = pipelines.registration_ransac_based_on_feature_matching(
        source.fpfh_cloud, target.fpfh_cloud, source.fpfh, target.fpfh,
        True,                                                    # associação mútua
        distance,
        pipelines.TransformationEstimationPointToPoint(False),
        3,                                                       # pontos por hipótese
        [pipelines.CorrespondenceCheckerBasedOnEdgeLength(0.9),
         pipelines.CorrespondenceCheckerBasedOnDistance(distance)],
        pipelines.RANSACConvergenceCriteria(reg.fpfh_ransac_max_iterations,
                                            reg.fpfh_ransac_confidence))
    return result.transformation


def sift_candidate(source, target, reg, rng):
    """Estimativa T_target_source com SIFT + RANSAC, ou None se houver poucos inliers."""
    import cv2
    if source.sift_descriptors is None or target.sift_descriptors is None:
        return None
    matches = cv2.BFMatcher().knnMatch(source.sift_descriptors, target.sift_descriptors, k=2)
    good = [m[0] for m in matches if len(m) == 2 and m[0].distance < reg.sift_ratio_test * m[1].distance]
    src = np.array([source.sift_points[m.queryIdx] for m in good]).reshape(-1, 3)
    tgt = np.array([target.sift_points[m.trainIdx] for m in good]).reshape(-1, 3)
    valid = ~np.isnan(src).any(axis=1) & ~np.isnan(tgt).any(axis=1)
    T, inliers = ransac_rigid(src[valid], tgt[valid], reg.sift_ransac_iterations,
                              reg.sift_ransac_threshold, rng)
    if inliers < reg.sift_min_inliers:
        return None
    return T


# ---------------------------------------------------------------------------
# 3. ICP colorido e score
# ---------------------------------------------------------------------------

def colored_icp(source, target, T_initial, level, reg):
    """ICP colorido na escala `level` (índice em icp_voxel_sizes).

    Se a estimativa inicial estiver tão longe que não há nenhuma correspondência,
    o Open3D lança RuntimeError. Nesse caso devolve-se a estimativa inicial: o
    candidato fica com um score baixo e perde para os outros, em vez de deitar
    abaixo o registo de toda a cena.
    """
    import open3d as o3d
    pipelines = o3d.pipelines.registration
    voxel = reg.icp_voxel_sizes[level]
    try:
        result = pipelines.registration_colored_icp(
            source.levels[level], target.levels[level], reg.icp_distance_factor * voxel, T_initial,
            pipelines.TransformationEstimationForColoredICP(lambda_geometric=reg.icp_lambda_geometric),
            pipelines.ICPConvergenceCriteria(relative_fitness=1e-6, relative_rmse=1e-6,
                                             max_iteration=reg.icp_max_iterations[level]))
    except RuntimeError as error:
        log.debug("ICP colorido sem correspondências (%s <- %s): %s", target.name, source.name, error)
        return T_initial
    return result.transformation


def color_consistent_score(source, target, T, level, reg):
    """Fração dos pontos do source que, depois de T, têm um vizinho no target
    a menos da distância do ICP E com cor parecida (todas as componentes RGB
    a diferir menos de `score_max_color_difference`)."""
    from scipy.spatial import cKDTree
    source_cloud, target_cloud = source.levels[level], target.levels[level]
    voxel = reg.icp_voxel_sizes[level]
    source_points = np.asarray(source_cloud.points) @ T[:3, :3].T + T[:3, 3]
    distances, indices = cKDTree(np.asarray(target_cloud.points)).query(
        source_points, distance_upper_bound=reg.icp_distance_factor * voxel)
    found = np.isfinite(distances)
    color_difference = np.abs(np.asarray(source_cloud.colors)[found]
                              - np.asarray(target_cloud.colors)[indices[found]]).max(axis=1)
    return float((color_difference < reg.score_max_color_difference).sum() / len(source_points))


def transforms_agree(T_a, T_b, reg):
    """Duas transformações são "a mesma" se diferirem menos do que os limiares."""
    E = np.linalg.inv(T_a) @ T_b
    return (np.linalg.norm(E[:3, 3]) * 1000 < reg.candidates_agreement_mm
            and rotation_angle_deg(E) < reg.candidates_agreement_deg)


def generate_candidates(source, target, reg, rng):
    """Gerador das estimativas iniciais: primeiro SIFT (rápido), depois FPFH."""
    T = sift_candidate(source, target, reg, rng)
    if T is not None:
        yield "sift", T
    for trial in range(reg.fpfh_ransac_trials):
        yield f"fpfh#{trial}", fpfh_candidate(source, target, reg)


def register_pair(source, target, reg, rng):
    """Registo de um par: candidatos -> ICP grosseiro -> melhor score -> ICP fino.

    Os candidatos são avaliados um a um. Assim que dois chegam à mesma
    transformação depois do ICP grosseiro, pára-se: é muito improvável que
    duas estimativas independentes erradas coincidam.
    """
    start = time.perf_counter()
    refined = []      # (score, rótulo, T) de cada candidato, depois do ICP grosseiro
    for label, T in generate_candidates(source, target, reg, rng):
        T = colored_icp(source, target, T, 0, reg)
        score = color_consistent_score(source, target, T, 0, reg)
        agrees = any(transforms_agree(T, other, reg) for _, _, other in refined)
        refined.append((score, label, T))
        if agrees:
            break
    _, best_label, T = max(refined, key=lambda c: c[0])
    return refine_pair(source, target, T, reg, best_label,
                       [(c[1], round(c[0], 3)) for c in refined], start_level=1, start=start)


def refine_pair(source, target, T_initial, reg, label, candidate_scores=(), start_level=0, start=None):
    """ICP colorido a partir de T_initial (das escalas start_level em diante), score e informação."""
    import open3d as o3d
    start = time.perf_counter() if start is None else start
    T = T_initial
    for level in range(start_level, len(reg.icp_voxel_sizes)):
        T = colored_icp(source, target, T, level, reg)

    finest = len(reg.icp_voxel_sizes) - 1
    score = color_consistent_score(source, target, T, finest, reg)
    information = o3d.pipelines.registration.get_information_matrix_from_point_clouds(
        source.levels[finest], target.levels[finest],
        reg.icp_distance_factor * reg.icp_voxel_sizes[finest], T)
    return PairResult(target.name, source.name, T, score, label, list(candidate_scores), information,
                      time.perf_counter() - start)


# ---------------------------------------------------------------------------
# 4. Combinação dos pares
# ---------------------------------------------------------------------------

def propagate_poses(names, reference, pairs):
    """Poses iniciais T_ref_camera: parte da referência e vai compondo pelos pares.

    Os pares são usados pela ordem da lista (primeiro os consecutivos), por
    isso, com todos os pares válidos, isto é exatamente o encadeamento
    T_0_1 · T_1_2 · ... Câmaras sem ligação ficam de fora (o chamador decide).
    """
    poses = {reference: np.eye(4)}
    changed = True
    while changed:
        changed = False
        for pair in pairs:
            if pair.target in poses and pair.source not in poses:
                poses[pair.source] = poses[pair.target] @ pair.T_target_source
                changed = True
            elif pair.source in poses and pair.target not in poses:
                poses[pair.target] = poses[pair.source] @ np.linalg.inv(pair.T_target_source)
                changed = True
    return poses


def optimize_pose_graph(names, reference, initial_poses, pairs, reg):
    """Otimização do grafo de poses do Open3D (Levenberg-Marquardt).

    Nós: as câmaras, com as poses iniciais do encadeamento. Arestas: os pares,
    cada um com a sua matriz de informação. As arestas que não ligam imagens
    consecutivas (o fecho do ciclo) ficam marcadas como "incertas" e são
    descartadas pela otimização se forem incoerentes com as restantes.
    """
    import open3d as o3d
    pipelines = o3d.pipelines.registration
    index = {name: i for i, name in enumerate(names)}
    graph = pipelines.PoseGraph()
    for name in names:
        graph.nodes.append(pipelines.PoseGraphNode(initial_poses[name]))
    for pair in pairs:
        i, j = index[pair.target], index[pair.source]
        uncertain = abs(i - j) != 1
        # Aresta do Open3D: (source_id, target_id, T_target_source)
        graph.edges.append(pipelines.PoseGraphEdge(j, i, pair.T_target_source,
                                                   pair.information, uncertain=uncertain))
    option = pipelines.GlobalOptimizationOption(
        max_correspondence_distance=reg.icp_distance_factor * reg.icp_voxel_sizes[-1],
        edge_prune_threshold=reg.pose_graph_edge_prune_threshold,
        reference_node=index[reference])
    previous = o3d.utility.get_verbosity_level()
    o3d.utility.set_verbosity_level(o3d.utility.VerbosityLevel.Error)
    try:
        pipelines.global_optimization(graph, pipelines.GlobalOptimizationLevenbergMarquardt(),
                                      pipelines.GlobalOptimizationConvergenceCriteria(), option)
    finally:
        o3d.utility.set_verbosity_level(previous)

    T_reference_inv = np.linalg.inv(graph.nodes[index[reference]].pose)
    return {name: T_reference_inv @ graph.nodes[index[name]].pose for name in names}


def loop_closure_error(chain_poses, pairs, names):
    """Erro do ciclo: T_0_{n-1} (encadeado) · T_{n-1}_0 (registado) devia ser a identidade."""
    first, last = names[0], names[-1]
    closing = next((p for p in pairs if p.target == last and p.source == first), None)
    if closing is None or last not in chain_poses:
        return None, None
    E = chain_poses[last] @ closing.T_target_source
    return float(np.linalg.norm(E[:3, 3]) * 1000), rotation_angle_deg(E)


# ---------------------------------------------------------------------------
# Função principal
# ---------------------------------------------------------------------------

def refine_from_poses(prepared, pair_names, poses, reg, label):
    """Regista pares (target, source) só com ICP, a partir das poses já conhecidas.

    Aceita os que ficam com score >= min_pair_score. Pares com alguma câmara
    ainda sem pose são ignorados.
    """
    accepted = []
    for target, source in pair_names:
        if target not in poses or source not in poses:
            continue
        T_initial = np.linalg.inv(poses[target]) @ poses[source]
        try:
            pair = refine_pair(prepared[source], prepared[target], T_initial, reg, label)
        except Exception as error:  # noqa: BLE001
            log.warning("Par %s <- %s (%s) falhou: %s", target, source, label, error)
            continue
        ok = pair.score >= reg.min_pair_score
        log.info("Par %s <- %s (%s): score %.3f%s", target, source, label, pair.score,
                 "" if ok else " (rejeitado)")
        if ok:
            accepted.append(pair)
    return accepted


def register_scene(scene, params):
    """Registo completo de uma cena. Devolve um RegistrationResult."""
    import open3d as o3d
    reg = params.registration
    o3d.utility.random.seed(reg.seed)
    rng = np.random.default_rng(reg.seed)
    names = scene.image_names
    reference = scene.camera0_name

    start = time.perf_counter()
    prepared = {name: prepare_cloud(scene, name, params) for name in names}
    log.info("Pré-processamento: %.1f s", time.perf_counter() - start)

    # Pares consecutivos (0-1, 1-2, ...) e o par que fecha o ciclo (última -> primeira).
    pair_names = [(names[k], names[k + 1]) for k in range(len(names) - 1)]
    if len(names) > 2:
        pair_names.append((names[-1], names[0]))

    pairs, rejected = [], []
    for target, source in pair_names:
        try:
            pair = register_pair(prepared[source], prepared[target], reg, rng)
        except Exception as error:  # noqa: BLE001 - um par falhado não pode deitar abaixo os outros
            log.warning("Par %s <- %s falhou: %s", target, source, error)
            rejected.append((target, source))
            continue
        log.info("Par %s <- %s: score %.3f (%s; candidatos %s) %.1f s", target, source,
                 pair.score, pair.candidate, pair.candidate_scores, pair.seconds)
        if pair.score < reg.min_pair_score:
            log.warning("Par %s <- %s rejeitado (score %.3f < %.3f)", target, source,
                        pair.score, reg.min_pair_score)
            rejected.append((target, source))
            continue
        pairs.append(pair)

    # Pares rejeitados: nova tentativa a partir da composição do resto do anel.
    # Ex.: sem 0 <- 1, a pose de 1 vem de 0 -> 7 -> 6 -> ... -> 2 -> 1, com o erro
    # acumulado (~1-2 cm), que é uma estimativa inicial boa para o ICP colorido.
    if rejected and reg.retry_rejected_from_loop:
        pairs += refine_from_poses(prepared, rejected, propagate_poses(names, reference, pairs),
                                   reg, "resto do anel")
        # Repõe a ordem do anel: o encadeamento (e o erro do fecho) segue 0 -> 1 -> 2 ...
        order = {pair: k for k, pair in enumerate(pair_names)}
        pairs.sort(key=lambda p: order[(p.target, p.source)])

    # Arestas a dois passos (0-2, 1-3, ...): só ICP, a partir da composição de dois pares
    # consecutivos. Dão redundância ao grafo: se um par falhar, há outro caminho, e o
    # erro de cada par é "votado" por mais do que uma aresta.
    extra_pairs = []
    if reg.skip_one_edges and len(names) > 3:
        skip = [(names[k], names[(k + 2) % len(names)]) for k in range(len(names))
                if k + 2 < len(names) or len(names) > 4]
        extra_pairs = refine_from_poses(prepared, skip, propagate_poses(names, reference, pairs),
                                        reg, "dois passos")

    chain = propagate_poses(names, reference, pairs)
    loop_mm, loop_deg = loop_closure_error(chain, pairs, names)
    if loop_mm is not None:
        log.info("Fecho do ciclo (encadeamento): %.1f mm, %.2f graus", loop_mm, loop_deg)

    missing = [n for n in names if n not in chain]
    if missing:
        log.warning("Câmaras sem registo (ficam na identidade): %s", missing)
        for name in missing:
            chain[name] = np.eye(4)

    if reg.method == "pose_graph" and len(pairs) >= 2:
        poses = optimize_pose_graph(names, reference, chain, pairs + extra_pairs, reg)
    else:
        poses = chain
    log.info("Registo total: %.1f s", time.perf_counter() - start)
    return RegistrationResult(poses, pairs, loop_mm, loop_deg, reg.method, extra_pairs)


def register_cameras(scene, params):
    """Interface usada pelo pipeline: {nome_imagem: T_camera0_camera}."""
    return register_scene(scene, params).poses


# ---------------------------------------------------------------------------
# 5. Agregação
# ---------------------------------------------------------------------------

def aggregate_point_clouds(scene, poses, voxel_size=None):
    """Junta todas as nuvens (resolução original) no referencial da camera0.

    Devolve (nuvem agregada, np.ndarray com o índice da câmara de cada ponto).
    O índice serve para colorir os pontos por câmara. Com `voxel_size`, a nuvem
    é reduzida no fim (o índice da câmara deixa então de estar disponível).
    """
    import open3d as o3d
    aggregated = o3d.geometry.PointCloud()
    camera_ids = []
    for k, name in enumerate(scene.image_names):
        cloud = scene.load_point_cloud(name)
        cloud.remove_non_finite_points()
        cloud.transform(poses[name])
        aggregated += cloud
        camera_ids.append(np.full(len(cloud.points), k))
    camera_ids = np.concatenate(camera_ids) if camera_ids else np.zeros(0, dtype=int)
    if voxel_size:
        return aggregated.voxel_down_sample(voxel_size), None
    return aggregated, camera_ids
