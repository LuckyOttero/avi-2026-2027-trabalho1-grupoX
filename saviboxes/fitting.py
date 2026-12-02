"""
Parte 3 - Método principal: ajuste das caixas por otimização.

Modelo
  Cada caixa é descrita no referencial da mesa por 7 parâmetros:
      x, y   centro em planta
      z      altura da BASE acima da mesa (0 = assente na mesa)
      yaw    rotação em torno do z da mesa
      length, width, height
  O eixo z da caixa é sempre o da mesa, por isso não há roll nem pitch.

Função objetivo (scipy.optimize.least_squares)
  1. Um resíduo por ponto: a distância do ponto à SUPERFÍCIE VISÍVEL (topo e
     lados, sem a base) da caixa que melhor o explica (a mais próxima). A associação ponto -> caixa é feita
     DENTRO da função, em cada avaliação (np.min sobre as caixas): não há ciclo
     exterior a alternar entre associar e otimizar.
  2. Penalização de sobreposição (profundidade de penetração): duas caixas
     não podem ocupar o mesmo espaço.
     Sem ela, uma caixa pode crescer para dentro da outra (pela face que as
     duas partilham, que nenhuma câmara vê) sem que nenhum ponto fique pior.
  3. Resíduos modelo -> dados no topo: o topo visível de cada caixa tem de ter
     pontos observados perto (as câmaras estão acima). Sem isto, uma caixa pode
     crescer para uma zona sem pontos sem custo nenhum.
  4. Penalização de suporte (só caixas empilhadas): a base tem de assentar no
     topo de uma caixa que esteja por baixo. Sem ela, a base de uma caixa
     empilhada pode descer para dentro da de baixo (ninguém vê essa face).
  As caixas que na estimativa inicial estão assentes na mesa ficam com z = 0
  fixo (não é um parâmetro): a face de baixo nunca é vista, e com z livre a
  caixa poderia subir ou descer sem custo.

Cor na função objetivo (opção fitting.use_color; Nível 4, abordagem (c))
  Cada caixa recebe uma das cores dominantes do grupo e o resíduo de cada
  ponto passa a ser √(d_geométrica² + (color_weight · d_cor)²): o ponto escolhe
  a caixa que melhor explica a sua posição E a sua cor.

Robustez
  loss = "soft_l1" (Parte 06, Ex. 5): resíduos maiores do que f_scale pesam
  linearmente e não ao quadrado, por isso uns poucos pontos errados (flying
  pixels, restos da mesa) não puxam a caixa.

Estimativa inicial (Parte 06, Ex. 6: o resultado depende muito dela)
  Cada grupo da segmentação recebe um número de caixas. Com uma caixa, a
  estimativa vem de um retângulo robusto (área mínima com 98% dos pontos,
  robust_rectangle) e do pico mais alto do histograma de z (top_height).
  Com várias caixas no mesmo grupo (Nível 3), dividem-se os pontos de muitas
  maneiras (planos verticais de corte a vários ângulos e posições, k-means em
  xy e em xyz), ordenam-se pelo custo sem otimizar, otimizam-se as melhores
  (com pelo menos uma de cada família) e escolhe-se com choose_result.
"""

import logging
import time
from dataclasses import dataclass, field

import numpy as np

from saviboxes.geometry import BoxParams, box_params_to_transform, intersection_volume

log = logging.getLogger(__name__)

PARAMS_PER_BOX = 7
Z_INDEX = 2                    # posição do z dentro dos 7 parâmetros de uma caixa
PERCENTILE_LOW, PERCENTILE_HIGH = 1, 99     # percentis usados nas estimativas iniciais (ignoram extremos)
RECT_COARSE_STEP_DEG, RECT_FINE_STEP_DEG = 10.0, 1.0   # ângulos testados no retângulo robusto
FD_RELATIVE_STEP = np.sqrt(np.finfo(float).eps)   # passo das diferenças finitas (o mesmo do scipy)
MAX_ATTEMPTS_FACTOR = 3                     # arranques otimizados, no máximo: 3 × top_candidates


@dataclass
class FitResult:
    """Resultado do ajuste de um grupo de pontos."""
    boxes: list                                  # [BoxParams] no referencial da mesa
    cost: float                                  # custo final (com a loss robusta)
    initialization: str                          # que estimativa inicial ganhou
    history: list = field(default_factory=list)  # [[BoxParams]] ao longo da otimização
    seconds: float = 0.0
    box_chroma: object = None                    # cor (cromaticidade) de cada caixa, se use_color


# ---------------------------------------------------------------------------
# Modelo: parâmetros <-> caixas e distância à superfície
# ---------------------------------------------------------------------------

def boxes_to_vector(boxes):
    return np.array([[b.x, b.y, b.z, b.yaw, b.length, b.width, b.height] for b in boxes]).ravel()


def vector_to_boxes(vector):
    return [BoxParams(*row) for row in vector.reshape(-1, PARAMS_PER_BOX)]


def distance_to_box_surface(points, box):
    """Distância de cada ponto à superfície VISÍVEL da caixa: o topo e os 4 lados.

    A face de baixo nunca é vista (assenta na mesa ou noutra caixa), por isso
    não pode explicar pontos. Se pudesse, uma caixa empilhada podia alargar-se
    por cima do topo da caixa de baixo sem custo: os pontos desse topo ficam
    exatamente à altura da sua face de baixo.

    Os pontos passam para o referencial da caixa (q), com meias dimensões h.
    Distância a cada face, que é um retângulo:
        topo (z = +h_z):     √(max(|q_x|-h_x, 0)² + max(|q_y|-h_y, 0)² + (q_z - h_z)²)
        lados x (|x| = h_x): √((|q_x|-h_x)² + max(|q_y|-h_y, 0)² + max(|q_z|-h_z, 0)²)
        lados y:             análogo
    Usar |q_x| junta as duas faces opostas numa só conta. Fica o mínimo das três.
    """
    c, s = np.cos(box.yaw), np.sin(box.yaw)
    dx, dy = points[:, 0] - box.x, points[:, 1] - box.y
    qx = np.abs(c * dx + s * dy)
    qy = np.abs(-s * dx + c * dy)
    qz = points[:, 2] - (box.z + box.height / 2)
    hx, hy, hz = box.length / 2, box.width / 2, box.height / 2
    out_x, out_y = np.maximum(qx - hx, 0.0), np.maximum(qy - hy, 0.0)
    out_z = np.maximum(np.abs(qz) - hz, 0.0)
    top = np.sqrt(out_x ** 2 + out_y ** 2 + (qz - hz) ** 2)
    side_x = np.sqrt((qx - hx) ** 2 + out_y ** 2 + out_z ** 2)
    side_y = np.sqrt(out_x ** 2 + (qy - hy) ** 2 + out_z ** 2)
    return np.minimum(top, np.minimum(side_x, side_y))


def point_residuals(points, boxes):
    """Distância de cada ponto à caixa que melhor o explica, e o índice dessa caixa."""
    distances = np.stack([distance_to_box_surface(points, b) for b in boxes])
    return distances.min(axis=0), distances.argmin(axis=0)


# ---------------------------------------------------------------------------
# Penalizações
# ---------------------------------------------------------------------------

def penetration_depth(box_a, box_b):
    """Quanto duas caixas (com z vertical) se interpenetram, em metros.

    Teorema do eixo separador: duas caixas convexas não se sobrepõem se houver
    um eixo em que as projeções não se sobrepõem. Os eixos a testar são os eixos
    x e y de cada caixa (em planta) e o z. A penetração é a MENOR sobreposição
    das projeções: é o deslocamento mínimo que separa as caixas. Vale 0 se as
    caixas estiverem afastadas ou só se tocarem, e cresce linearmente com a
    espessura da sobreposição (ao contrário da raiz cúbica do volume, que tem
    derivada infinita em zero e faz caixas encostadas repelirem-se).
    """
    from saviboxes.geometry import box_corners_xy
    corners_a, corners_b = box_corners_xy(box_a), box_corners_xy(box_b)
    overlaps = [min(box_a.z + box_a.height, box_b.z + box_b.height) - max(box_a.z, box_b.z)]
    for yaw in (box_a.yaw, box_b.yaw):
        for axis in (np.array([np.cos(yaw), np.sin(yaw)]), np.array([-np.sin(yaw), np.cos(yaw)])):
            pa, pb = corners_a @ axis, corners_b @ axis
            overlaps.append(min(pa.max(), pb.max()) - max(pa.min(), pb.min()))
    return max(0.0, min(overlaps))


def overlap_residuals(boxes):
    """Um resíduo por par de caixas: a profundidade de penetração (m)."""
    return np.array([penetration_depth(boxes[i], boxes[j])
                     for i in range(len(boxes)) for j in range(i + 1, len(boxes))])


def support_residuals(boxes, free_z):
    """Para cada caixa empilhada: distância da base ao topo da caixa que a suporta.

    A caixa de suporte é a que se sobrepõe em planta e tem o topo mais perto da
    base (por baixo do centro da caixa de cima). Sem nenhuma, o suporte é a mesa.
    """
    residuals = []
    for i, box in enumerate(boxes):
        if not free_z[i]:
            continue
        support = 0.0
        best = abs(box.z)
        for j, other in enumerate(boxes):
            if j == i:
                continue
            top = other.z + other.height
            stacked_below = top < box.z + box.height / 2
            footprint = intersection_volume(
                BoxParams(box.x, box.y, 0, box.yaw, box.length, box.width, 1),
                BoxParams(other.x, other.y, 0, other.yaw, other.length, other.width, 1))
            if stacked_below and footprint > 0 and abs(box.z - top) < best:
                support, best = top, abs(box.z - top)
        residuals.append(box.z - support)
    return np.array(residuals)


def top_samples(box, samples_per_side):
    """Pontos numa grelha sobre o topo da caixa (no referencial da mesa)."""
    fractions = (np.arange(samples_per_side) + 0.5) / samples_per_side - 0.5
    u, v = np.meshgrid(fractions * box.length, fractions * box.width)
    c, s = np.cos(box.yaw), np.sin(box.yaw)
    x = box.x + c * u.ravel() - s * v.ravel()
    y = box.y + s * u.ravel() + c * v.ravel()
    return np.stack([x, y, np.full(x.shape, box.z + box.height)], axis=1)


def covered_by_higher_box(samples, box, boxes):
    """Amostras do topo de `box` que ficam por baixo de outra caixa mais alta."""
    covered = np.zeros(len(samples), dtype=bool)
    for other in boxes:
        if other is not box and other.z + other.height > box.z + box.height:
            c, s = np.cos(other.yaw), np.sin(other.yaw)
            dx, dy = samples[:, 0] - other.x, samples[:, 1] - other.y
            covered |= ((np.abs(c * dx + s * dy) <= other.length / 2)
                        & (np.abs(-s * dx + c * dy) <= other.width / 2))
    return covered


def top_evidence_residuals(boxes, tree, params):
    """Resíduos modelo -> dados: distância de cada amostra do topo ao ponto observado mais próximo.

    Os resíduos dos pontos (dados -> modelo) não penalizam uma caixa que cresce
    para uma zona sem pontos: se não há pontos, não há resíduos. Mas o topo de
    uma caixa real é sempre visto (as câmaras estão acima da mesa), exceto onde
    outra caixa mais alta o tapa. Por isso cada amostra do topo visível tem de
    ter um ponto observado perto; as amostras tapadas valem 0 (o vetor de
    resíduos tem sempre o mesmo tamanho, como o least_squares exige).
    """
    residuals = []
    for box in boxes:
        samples = top_samples(box, params.top_samples_per_side)
        distances, _ = tree.query(samples)
        distances = np.minimum(distances, params.top_evidence_cap)
        distances[covered_by_higher_box(samples, box, boxes)] = 0.0
        residuals.append(distances)
    return np.concatenate(residuals)


# ---------------------------------------------------------------------------
# Otimização
# ---------------------------------------------------------------------------

def robust_cost(residuals, params):
    """Custo como o do least_squares: 0.5 · Σ f² · ρ((r/f)²), com a loss escolhida."""
    z = (residuals / params.f_scale) ** 2
    rho = {"linear": lambda z: z,
           "soft_l1": lambda z: 2 * (np.sqrt(1 + z) - 1),
           "huber": lambda z: np.where(z <= 1, z, 2 * np.sqrt(z) - 1),
           "cauchy": np.log1p,
           "arctan": np.arctan}[params.loss](z)
    return 0.5 * params.f_scale ** 2 * float(np.sum(rho))


class BoxFittingProblem:
    """Função objetivo e limites para ajustar caixas a pontos.

    Cada ponto e cada caixa pertencem a um grupo da segmentação; um ponto só
    pode ser explicado por caixas do seu grupo. A penalização de sobreposição
    abrange TODAS as caixas: duas caixas de grupos diferentes (ex.: separados
    pela cor, no Nível 4) também não podem ocupar o mesmo espaço.
    """

    def __init__(self, points, initial_boxes, params, point_groups=None, box_groups=None,
                 point_chroma=None, box_chroma=None):
        self.points = points
        self.params = params
        # Termo de cor (Nível 4, abordagem (c)): distância de cor ponto-caixa, em metros
        # equivalentes. Não depende dos parâmetros geométricos, por isso calcula-se uma vez.
        self.color_distance = None
        if point_chroma is not None and box_chroma is not None:
            self.color_distance = params.color_weight * np.linalg.norm(
                point_chroma[None, :, :] - np.asarray(box_chroma)[:, None, :], axis=2)
        self.full = boxes_to_vector(initial_boxes)
        n_boxes = len(initial_boxes)
        point_groups = np.zeros(len(points), int) if point_groups is None else np.asarray(point_groups)
        box_groups = np.zeros(n_boxes, int) if box_groups is None else np.asarray(box_groups)
        # forbidden[k, i] = a caixa k não pode explicar o ponto i (grupos diferentes)
        self.forbidden = box_groups[:, None] != point_groups[None, :]
        # Caixas assentes na mesa: z = 0 fixo (fora do vetor de parâmetros livres).
        self.free_z = [b.z >= params.on_table_height for b in initial_boxes]
        self.mask = np.ones(len(self.full), dtype=bool)
        for i, free in enumerate(self.free_z):
            if not free:
                self.full[i * PARAMS_PER_BOX + Z_INDEX] = 0.0
                self.mask[i * PARAMS_PER_BOX + Z_INDEX] = False
        # Pesos das penalizações proporcionais ao número de pontos, para que
        # tenham a mesma importância relativa com 1000 ou 10000 pontos
        # (Parte 06, Ex. 3: o least_squares soma os quadrados de TODOS os resíduos).
        self.overlap_weight = params.overlap_weight * len(points)
        self.support_weight = params.support_weight * len(points)
        # Os resíduos do topo são poucos (8 x 8 por caixa) face aos milhares de
        # pontos: o peso √(N / amostras) dá-lhes a mesma importância total.
        from scipy.spatial import cKDTree
        self.tree = cKDTree(points)
        n_samples = n_boxes * params.top_samples_per_side ** 2
        self.top_weight = params.top_evidence_weight * np.sqrt(len(points) / n_samples)
        self.history = []
        self.best_cost = np.inf

    def boxes(self, free_vector):
        full = self.full.copy()
        full[self.mask] = free_vector
        return vector_to_boxes(full)

    def initial_vector(self):
        return self.full[self.mask]

    def bounds(self):
        p = self.params
        lower, upper = [], []
        for _ in range(len(self.full) // PARAMS_PER_BOX):
            lower += [-np.inf, -np.inf, 0.0, -np.inf] + [p.min_dimension] * 3
            upper += [np.inf, np.inf, np.inf, np.inf] + [p.max_dimension] * 3
        return np.array(lower)[self.mask], np.array(upper)[self.mask]

    def box_row(self, k, box):
        """Distância de todos os pontos à caixa k (geométrica, ou combinada com a cor)."""
        d = distance_to_box_surface(self.points, box)
        if self.color_distance is not None:
            d = np.sqrt(d ** 2 + self.color_distance[k] ** 2)
        d[self.forbidden[k]] = np.inf
        return d

    def distance_matrix(self, boxes):
        """D[k, i] = distância do ponto i à caixa k (infinita se forem de grupos diferentes)."""
        return np.stack([self.box_row(k, b) for k, b in enumerate(boxes)])

    def assemble(self, boxes, D):
        """Vetor de resíduos a partir das caixas e da matriz de distâncias."""
        # Associação ponto -> caixa recalculada AQUI, em cada avaliação (o min).
        parts = [D.min(axis=0)]
        if len(boxes) > 1:
            parts.append(self.overlap_weight * overlap_residuals(boxes))
        if any(self.free_z):
            parts.append(self.support_weight * support_residuals(boxes, self.free_z))
        parts.append(self.top_weight * top_evidence_residuals(boxes, self.tree, self.params))
        return np.concatenate(parts)

    def residuals(self, free_vector):
        boxes = self.boxes(free_vector)
        residuals = self.assemble(boxes, self.distance_matrix(boxes))
        if self.params.record_history:
            cost = float(np.sum(residuals ** 2))
            if cost < self.best_cost:       # guarda só quando melhora: evolução monótona
                self.best_cost = cost
                self.history.append(boxes)
        return residuals

    def jacobian(self, free_vector):
        """Jacobiano por diferenças finitas (como o "2-point" do scipy), mas mais barato.

        Mexer num parâmetro da caixa k só muda as distâncias à caixa k: em vez de
        recalcular as distâncias de todos os pontos a todas as caixas, recalcula-se
        só a linha k da matriz D. Com K caixas, isto é ~K vezes mais rápido.
        """
        boxes = self.boxes(free_vector)
        D = self.distance_matrix(boxes)
        r0 = self.assemble(boxes, D)
        lower, upper = self.bounds()
        free_to_full = np.flatnonzero(self.mask)
        J = np.empty((len(r0), len(free_vector)))
        for col, full_index in enumerate(free_to_full):
            k = full_index // PARAMS_PER_BOX
            step = FD_RELATIVE_STEP * max(1.0, abs(free_vector[col]))
            if free_vector[col] + step > upper[col]:
                step = -step                                   # não sair dos limites
            perturbed = free_vector.copy()
            perturbed[col] += step
            boxes_k = self.boxes(perturbed)
            D_k = D.copy()
            D_k[k] = self.box_row(k, boxes_k[k])
            J[:, col] = (self.assemble(boxes_k, D_k) - r0) / step
        return J


def optimize_boxes(points, initial_boxes, params, point_groups=None, box_groups=None,
                   point_chroma=None, box_chroma=None):
    """least_squares a partir de `initial_boxes`. Devolve (caixas, custo, histórico)."""
    from scipy.optimize import least_squares
    problem = BoxFittingProblem(points, initial_boxes, params, point_groups, box_groups,
                                point_chroma, box_chroma)
    lower, upper = problem.bounds()
    x0 = np.clip(problem.initial_vector(), lower, upper)
    # x_scale="jac": os parâmetros têm escalas muito diferentes (metros e radianos);
    # sem isto o otimizador avança devagar e esgota max_nfev sem convergir.
    result = least_squares(problem.residuals, x0, jac=problem.jacobian, bounds=(lower, upper), x_scale="jac",
                           loss=params.loss, f_scale=params.f_scale, max_nfev=params.max_nfev,
                           ftol=params.tolerance, xtol=params.tolerance)
    return problem.boxes(result.x), float(result.cost), problem.history


def initial_cost(points, boxes, params, point_chroma=None, box_chroma=None):
    """Custo das caixas SEM otimizar: serve para ordenar as estimativas iniciais."""
    problem = BoxFittingProblem(points, boxes, params, point_chroma=point_chroma, box_chroma=box_chroma)
    return robust_cost(problem.residuals(problem.initial_vector()), params)


# ---------------------------------------------------------------------------
# Estimativas iniciais
# ---------------------------------------------------------------------------

def top_height(z, params):
    """Altura do topo: a camada horizontal mais alta com muitos pontos.

    Num histograma de z, o topo de uma caixa é um pico (muitos pontos à mesma
    altura); os lados dão uma contagem baixa e uniforme. Isto é mais robusto do
    que o máximo ou um percentil, que mudam se a parte tiver alguns pontos de
    uma caixa vizinha mais alta.
    """
    bins = np.arange(z.min(), z.max() + params.top_height_bin, params.top_height_bin)
    if len(bins) < 3:
        return float(np.percentile(z, PERCENTILE_HIGH))
    counts, edges = np.histogram(z, bins=bins)
    peaks = np.flatnonzero(counts > params.top_height_peak_factor * np.median(counts[counts > 0]))
    if len(peaks) == 0:
        return float(np.percentile(z, PERCENTILE_HIGH))
    k = peaks.max()
    return float((edges[k] + edges[k + 1]) / 2)


def _percentile_rectangles(xy, angles):
    """Para cada ângulo: extensões (percentis) da projeção dos pontos nos dois eixos."""
    c, s = np.cos(angles), np.sin(angles)
    along_x = xy[:, :1] * c + xy[:, 1:] * s          # (N, ângulos)
    along_y = -xy[:, :1] * s + xy[:, 1:] * c
    low_x, high_x = np.percentile(along_x, [PERCENTILE_LOW, PERCENTILE_HIGH], axis=0)
    low_y, high_y = np.percentile(along_y, [PERCENTILE_LOW, PERCENTILE_HIGH], axis=0)
    return low_x, high_x, low_y, high_y


def robust_rectangle(xy):
    """Retângulo de área mínima que contém 98% dos pontos (percentis 1 e 99).

    O cv2.minAreaRect usa os pontos extremos: um só ponto solto alarga o
    retângulo. Aqui, para cada ângulo entre 0 e 90°, as extensões do retângulo
    são os percentis da projeção dos pontos nos dois eixos, e fica o ângulo com
    a menor área. Procura em dois passos: de 10 em 10° e depois de 1 em 1° à
    volta do melhor. Devolve (cx, cy, yaw, comprimento ao longo de x, ao longo de y).
    """
    coarse = np.radians(np.arange(0.0, 90.0, RECT_COARSE_STEP_DEG))
    low_x, high_x, low_y, high_y = _percentile_rectangles(xy, coarse)
    best = coarse[np.argmin((high_x - low_x) * (high_y - low_y))]
    fine = best + np.radians(np.arange(-RECT_COARSE_STEP_DEG, RECT_COARSE_STEP_DEG, RECT_FINE_STEP_DEG))
    low_x, high_x, low_y, high_y = _percentile_rectangles(xy, fine)
    k = int(np.argmin((high_x - low_x) * (high_y - low_y)))
    angle = fine[k]
    mid_x, mid_y = (low_x[k] + high_x[k]) / 2, (low_y[k] + high_y[k]) / 2
    center_x = mid_x * np.cos(angle) - mid_y * np.sin(angle)
    center_y = mid_x * np.sin(angle) + mid_y * np.cos(angle)
    return center_x, center_y, angle, high_x[k] - low_x[k], high_y[k] - low_y[k]


def box_from_points(points, params):
    """Caixa inicial que envolve os pontos: retângulo robusto em planta, topo pelo histograma de z."""
    cx, cy, yaw, length, width = robust_rectangle(points[:, :2])
    z_low = np.percentile(points[:, 2], PERCENTILE_LOW)
    z = 0.0 if z_low < params.on_table_height else z_low
    return BoxParams(float(cx), float(cy), float(z), float(yaw),
                     max(length, params.min_dimension), max(width, params.min_dimension),
                     max(top_height(points[:, 2], params) - z, params.min_dimension))


def seam_splits(points, params, coarsening=1):
    """Divisões em duas partes por um plano vertical (a "junta" entre duas caixas).

    Experimenta vários ângulos e, para cada um, várias posições do corte (quantis
    da projeção dos pontos). Duas caixas encostadas têm sempre uma face comum
    vertical, por isso uma destas divisões fica perto da divisão verdadeira.
    """
    xy = points[:, :2] - points[:, :2].mean(axis=0)
    quantiles = np.linspace(0, 1, params.seam_quantiles // coarsening + 2)[1:-1]
    for angle in np.arange(0.0, 180.0, params.seam_angle_step_deg * coarsening):
        direction = np.array([np.cos(np.radians(angle)), np.sin(np.radians(angle))])
        projection = xy @ direction
        for q, cut in zip(quantiles, np.quantile(projection, quantiles)):
            yield f"seam {angle:.0f}° q{q:.2f}", (projection > cut).astype(int)


def kmeans_splits(points, num_boxes, params, seeds=(0, 1, 2)):
    from scipy.cluster.vq import kmeans2
    scaled = points * np.array([1.0, 1.0, params.kmeans_z_scale])
    for seed in seeds:
        yield f"kmeans_xy #{seed}", kmeans2(points[:, :2], num_boxes, seed=seed, minit="++")[1]
        yield f"kmeans_xyz #{seed}", kmeans2(scaled, num_boxes, seed=seed, minit="++")[1]


def boxes_from_labels(points, labels, num_boxes, params):
    parts = [points[labels == k] for k in range(num_boxes)]
    if any(len(p) < 3 for p in parts):
        return None
    return [box_from_points(p, params) for p in parts]


def height_peaks(z, params):
    """Alturas das camadas horizontais com muitos pontos (os topos visíveis), da mais alta para a mais baixa.

    Mesmo histograma de z que top_height: um topo é um pico (muitos pontos à
    mesma altura). Bins de pico seguidos juntam-se num só topo, com a altura
    média pesada pelo número de pontos.
    """
    bins = np.arange(z.min(), z.max() + params.top_height_bin, params.top_height_bin)
    if len(bins) < 3:
        return []
    counts, edges = np.histogram(z, bins=bins)
    centers = (edges[:-1] + edges[1:]) / 2
    is_peak = counts > params.top_height_peak_factor * np.median(counts[counts > 0])
    peaks, run = [], []
    for k in range(len(counts) + 1):
        if k < len(counts) and is_peak[k]:
            run.append(k)
        elif run:
            peaks.append(float(np.average(centers[run], weights=counts[run])))
            run = []
    return sorted(peaks, reverse=True)


def layer_candidates(points, num_boxes, params):
    """Estimativa inicial "em camadas" (caixas empilhadas): cada topo é uma caixa.

    Numa pilha, os topos visíveis das caixas estão a alturas diferentes, e os
    pontos entre dois topos consecutivos (a "fatia" de z) são o topo e os lados
    de uma só caixa: a de cima tem lados acima do topo da de baixo, a de baixo
    abaixo dele. Por isso cada fatia dá o retângulo de uma caixa, com a base no
    topo seguinte (ou na mesa, para a mais baixa).
    O topo mais alto é o percentil 99 de z (o ponto mais alto é sempre um topo);
    os outros são os picos do histograma. Usam-se os num_boxes topos mais altos.
    Se não houver topos suficientes, não
    há candidato. Nos casos que não são pilhas, este candidato custa mais do que
    os outros e perde na escolha (choose_result).
    """
    band = params.top_coverage_band
    # O ponto mais alto do grupo está sempre no topo de uma caixa, mesmo que esse
    # topo seja pequeno e não chegue a ser um pico do histograma.
    highest = float(np.percentile(points[:, 2], PERCENTILE_HIGH))
    tops = [highest] + [h for h in height_peaks(points[:, 2], params) if h < highest - 2 * band]
    tops = tops[:num_boxes]
    if len(tops) < num_boxes:
        return []
    boxes = []
    for k, top in enumerate(tops):
        base = tops[k + 1] if k + 1 < len(tops) else 0.0
        layer = points[(points[:, 2] > base + band) & (points[:, 2] <= top + band)]
        if len(layer) < 3:
            return []
        cx, cy, yaw, length, width = robust_rectangle(layer[:, :2])
        boxes.append(BoxParams(float(cx), float(cy), float(base), float(yaw),
                               max(length, params.min_dimension), max(width, params.min_dimension),
                               max(top - base, params.min_dimension)))
    return [("layers", boxes)]


def candidate_initializations(points, num_boxes, params):
    """Lista de (nome, [BoxParams]) com todas as estimativas iniciais a considerar.

    - 1 caixa: o retângulo de área mínima.
    - 2 caixas: todas as juntas (seam_splits) e k-means.
    - mais caixas: k-means, e "descascar" uma caixa de cada vez com uma junta
      (uma caixa de um lado, as restantes, por k-means, do outro).
    - 2 ou mais caixas: também "em camadas" (pilhas), uma caixa por topo visível.
    """
    if num_boxes == 1:
        return [("min_area_rect", [box_from_points(points, params)])]
    candidates = []
    for name, labels in kmeans_splits(points, num_boxes, params):
        boxes = boxes_from_labels(points, labels, num_boxes, params)
        if boxes:
            candidates.append((name, boxes))
    candidates += layer_candidates(points, num_boxes, params)
    coarsening = 1 if num_boxes == 2 else params.multi_box_seam_coarsening
    for name, labels in seam_splits(points, params, coarsening):
        if num_boxes == 2:
            boxes = boxes_from_labels(points, labels, 2, params)
        else:
            single, rest = points[labels == 0], points[labels == 1]
            if len(single) < 3 or len(rest) < num_boxes:
                continue
            _, rest_labels = next(kmeans_splits(rest, num_boxes - 1, params, seeds=(0,)))
            rest_boxes = boxes_from_labels(rest, rest_labels, num_boxes - 1, params)
            boxes = [box_from_points(single, params)] + rest_boxes if rest_boxes else None
        if boxes:
            candidates.append((name, boxes))
    return candidates


def voxel_downsample(points, voxel, return_indices=False):
    """Um ponto por voxel (o primeiro), em numpy: rápido e sem converter para Open3D."""
    keys = np.floor(points / voxel).astype(np.int64)
    _, first = np.unique(keys, axis=0, return_index=True)
    first = np.sort(first)
    return first if return_indices else points[first]


# ---------------------------------------------------------------------------
# Cor (Nível 4, abordagem (c))
# ---------------------------------------------------------------------------

def color_centers(chroma, num_boxes, seed=0):
    """As `num_boxes` cores dominantes do grupo (k-means na cromaticidade)."""
    from scipy.cluster.vq import kmeans2
    if num_boxes == 1:
        return np.median(chroma, axis=0, keepdims=True)
    centers, _ = kmeans2(chroma, num_boxes, seed=seed, minit="++")
    return centers


def match_colors(points, chroma, boxes, centers):
    """Dá a cada caixa uma das cores dominantes (algoritmo húngaro).

    Cada ponto vai para a caixa geometricamente mais próxima; a cor média dos
    pontos de cada caixa é comparada com as cores dominantes e a associação
    caixa <-> cor minimiza a soma das diferenças.
    """
    from scipy.optimize import linear_sum_assignment
    _, owner = point_residuals(points, boxes)
    means = np.array([chroma[owner == k].mean(axis=0) if np.any(owner == k) else chroma.mean(axis=0)
                      for k in range(len(boxes))])
    cost = np.linalg.norm(means[:, None, :] - centers[None, :, :], axis=2)
    rows, cols = linear_sum_assignment(cost)
    assigned = np.empty_like(means)
    assigned[rows] = centers[cols]
    return assigned


def color_candidates(points, chroma, centers, params):
    """Estimativa inicial da cor: cada ponto vai para a cor dominante mais próxima.

    Só contam os pontos de cor inequívoca (a menos de color_init_max_distance da
    sua cor dominante): sombras e fronteiras entre caixas têm cores intermédias e
    alargariam as caixas iniciais.
    """
    distances = np.linalg.norm(chroma[:, None, :] - centers[None, :, :], axis=2)
    labels = np.argmin(distances, axis=1)
    labels[distances.min(axis=1) > params.color_init_max_distance] = -1
    boxes = boxes_from_labels(points, labels, len(centers), params)
    return [("color", boxes)] if boxes else []


def all_on_table(boxes, params):
    return all(b.z < params.on_table_height for b in boxes)


def top_coverage(points, box, others, params):
    """Fração do topo VISÍVEL da caixa que tem pontos.

    As câmaras estão acima da mesa, por isso o topo de uma caixa real tem
    sempre pontos, exceto onde está tapado por outra caixa mais alta (empilhada).
    O topo é dividido em células; conta-se a fração das células (não tapadas)
    com pelo menos um ponto à altura do topo.
    """
    cell = params.top_coverage_cell
    c, s = np.cos(box.yaw), np.sin(box.yaw)
    u = np.arange(-box.length / 2, box.length / 2, cell) + cell / 2
    v = np.arange(-box.width / 2, box.width / 2, cell) + cell / 2
    uu, vv = np.meshgrid(u, v)
    centers = np.stack([box.x + c * uu.ravel() - s * vv.ravel(),
                        box.y + s * uu.ravel() + c * vv.ravel()], axis=1)
    top = box.z + box.height
    # Células tapadas por uma caixa mais alta não contam.
    visible = np.ones(len(centers), dtype=bool)
    for other in others:
        if other.z + other.height > top + params.top_coverage_band:
            visible &= ~_inside_footprint(centers, other)
    if not visible.any():
        return 1.0
    near_top = points[np.abs(points[:, 2] - top) < params.top_coverage_band]
    dx, dy = near_top[:, 0] - box.x, near_top[:, 1] - box.y
    iu = np.floor((c * dx + s * dy + box.length / 2) / cell).astype(int)
    iv = np.floor((-s * dx + c * dy + box.width / 2) / cell).astype(int)
    ok = (iu >= 0) & (iu < len(u)) & (iv >= 0) & (iv < len(v))
    occupied = np.zeros((len(v), len(u)), dtype=bool)
    occupied[iv[ok], iu[ok]] = True
    return float(occupied.ravel()[visible].mean())


def _inside_footprint(xy, box):
    c, s = np.cos(box.yaw), np.sin(box.yaw)
    dx, dy = xy[:, 0] - box.x, xy[:, 1] - box.y
    return (np.abs(c * dx + s * dy) <= box.length / 2) & (np.abs(-s * dx + c * dy) <= box.width / 2)


def is_degenerate(points, boxes, params):
    """Há alguma caixa "fantasma", sem pontos no topo que a justifiquem?

    Ex.: uma fatia fina encostada a uma face, que só explica os pontos mais
    afastados dessa face (o ruído torna as faces "espessas"). O número de caixas
    é conhecido, por isso todas têm de ser caixas reais.
    """
    return any(top_coverage(points, b, boxes[:k] + boxes[k + 1:], params) < params.min_top_coverage
               for k, b in enumerate(boxes))


def balance(boxes):
    """Volume da menor caixa / volume da maior (1 = todas iguais)."""
    volumes = [b.volume for b in boxes]
    return min(volumes) / max(volumes)


def squareness(boxes):
    """Média de lado menor / lado maior em planta (1 = quadrados, perto de 0 = muito alongadas)."""
    return float(np.mean([min(b.length, b.width) / max(b.length, b.width) for b in boxes]))


def cost_tolerance(best_cost, relative, per_point_mm, num_points):
    """Diferença de custo que ainda conta como "quase igual".

    O custo é ~0.5 Σ r², por isso uma diferença de 0.5 · N · e² equivale a mudar
    o resíduo médio de cada ponto em ~e. Usa-se o maior entre isto e a parte
    relativa: sem ruído os custos são quase zero e só a relativa falharia.
    """
    return max(relative * best_cost, 0.5 * num_points * (per_point_mm / 1000.0) ** 2)


def choose_result(results, points, params):
    """Escolhe um resultado entre os vários arranques.

    1. Descarta as soluções degeneradas (se houver alguma que não o seja).
    2. Fica a de menor custo, MAS:
       - se houver uma só com caixas assentes na mesa com custo quase igual
         (on_table_preference), prefere-a. Duas caixas de alturas diferentes,
         encostadas e alinhadas, têm a mesma superfície visível que uma caixa
         comprida e baixa com outra em cima: sem informação para decidir,
         escolhe-se a explicação mais simples;
       - entre soluções empatadas (tie_tolerance: os dados não as distinguem,
         como no caso das caixas iguais e alinhadas), prefere a mais equilibrada
         em volume e com caixas menos alongadas, que é a de menor erro esperado.
    """
    valid = [r for r in results if not is_degenerate(points, r.boxes, params)] or results
    best = min(valid, key=lambda r: r.cost)
    on_table = [r for r in valid if all_on_table(r.boxes, params)]
    if on_table and not all_on_table(best.boxes, params):
        best_on_table = min(on_table, key=lambda r: r.cost)
        if best_on_table.cost <= best.cost + cost_tolerance(
                best.cost, params.on_table_preference, params.on_table_preference_mm, len(points)):
            best = best_on_table
    tolerance = cost_tolerance(best.cost, params.tie_tolerance, params.tie_tolerance_mm, len(points))
    ties = [r for r in valid if r.cost <= best.cost + tolerance
            and all_on_table(r.boxes, params) == all_on_table(best.boxes, params)]
    return max(ties, key=lambda r: balance(r.boxes) * squareness(r.boxes))


def family_of(name):
    """Família de uma estimativa inicial: "seam", "kmeans_xy", "kmeans_xyz", "layers", "color" ou "min_area_rect"."""
    return name.split()[0]


def diverse_ranking(candidates, costs):
    """Ordena as estimativas iniciais pelo custo, mas com o melhor de cada família à frente.

    Há dezenas de juntas parecidas e poucos k-means: só pelo custo, os primeiros
    lugares podem ser todos juntas, e a interpretação "empilhada" (que vem do
    k-means em xyz) nunca chegaria a ser otimizada. O custo inicial é só uma
    aproximação: duas famílias diferentes merecem ser experimentadas.
    """
    order = np.argsort(costs)
    first, seen = [], set()
    for k in order:
        family = family_of(candidates[k][0])
        if family not in seen:
            seen.add(family)
            first.append(k)
    rest = [k for k in order if k not in set(first)]
    return [candidates[k] for k in first + rest]


def fit_group(points, num_boxes, params, colors=None):
    """Ajusta `num_boxes` caixas a um grupo de pontos (no referencial da mesa).

    1. Gera muitas estimativas iniciais e ordena-as pelo custo sem otimizar
       (barato), com os pontos mais reduzidos;
    2. otimiza só as melhores (top_candidates), com pelo menos uma de cada família;
    3. escolhe o resultado (choose_result).
    Com params.use_color e `colors` (RGB dos pontos), a cor entra na função
    objetivo: cada caixa recebe uma das cores dominantes do grupo.
    """
    from saviboxes.segmentation import chromaticity
    start = time.perf_counter()
    keep = voxel_downsample(points, params.voxel_size, return_indices=True)
    points = points[keep]
    chroma = chromaticity(colors[keep]) if (params.use_color and colors is not None) else None
    keep_coarse = voxel_downsample(points, 2 * params.voxel_size, return_indices=True)
    coarse = points[keep_coarse]

    candidates = candidate_initializations(coarse, num_boxes, params)
    centers = None
    if chroma is not None:
        centers = color_centers(chroma, num_boxes)
        candidates += color_candidates(coarse, chroma[keep_coarse], centers, params)

    def box_colors(boxes):
        return None if centers is None else match_colors(coarse, chroma[keep_coarse], boxes, centers)

    coarse_chroma = None if chroma is None else chroma[keep_coarse]
    colors_of = [box_colors(boxes) for _, boxes in candidates]
    costs = [initial_cost(coarse, boxes, params, coarse_chroma, c)
             for (_, boxes), c in zip(candidates, colors_of)]
    color_by_name = {name: c for (name, _), c in zip(candidates, colors_of)}
    ranked = diverse_ranking(candidates, costs)

    # Otimiza pela ordem do custo inicial até ter `top_candidates` soluções não
    # degeneradas (no máximo MAX_ATTEMPTS_FACTOR vezes mais tentativas).
    families = len({family_of(name) for name, _ in candidates})
    wanted = max(params.top_candidates, families)
    results, valid = [], 0
    for name, initial in ranked[:MAX_ATTEMPTS_FACTOR * wanted]:
        box_chroma = color_by_name[name]
        boxes, cost, history = optimize_boxes(points, initial, params,
                                              point_chroma=chroma, box_chroma=box_chroma)
        degenerate = is_degenerate(points, boxes, params)
        log.debug("  arranque %s: custo %.4f%s", name, cost, " (degenerada)" if degenerate else "")
        results.append(FitResult(boxes, cost, name, [initial] + history, box_chroma=box_chroma))
        valid += not degenerate
        if valid >= wanted:
            break
    best = choose_result(results, points, params)
    best.seconds = time.perf_counter() - start
    return best


# ---------------------------------------------------------------------------
# Distribuição das caixas pelos grupos e interface do pipeline
# ---------------------------------------------------------------------------

def boxes_per_group(group_sizes, num_boxes):
    """Quantas caixas cabem a cada grupo (por omissão: os maiores grupos recebem as que sobram).

    Cada grupo recebe uma caixa (até acabarem). As caixas que sobram vão, uma a
    uma, para o grupo com mais pontos por caixa: um grupo com o dobro dos pontos
    dos outros tem provavelmente duas caixas.
    """
    counts = [0] * len(group_sizes)
    order = np.argsort(group_sizes)[::-1]
    for k in order[:num_boxes]:
        counts[k] = 1
    for _ in range(num_boxes - sum(counts)):
        k = int(np.argmax([s / max(c, 1) if c else 0 for s, c in zip(group_sizes, counts)]))
        counts[k] += 1
    return counts


def table_boxes_to_estimates(boxes, T_camera0_table, source):
    """BoxParams (referencial da mesa) -> BoxEstimate (referencial da camera0)."""
    from saviboxes.result_io import BoxEstimate
    return [BoxEstimate(T_camera0_table @ box_params_to_transform(b), b.length, b.width,
                        b.height, source=source) for b in boxes]


def fit_segmentation(segmentation, num_boxes, params):
    """Ajusta as caixas a todos os grupos e faz um ajuste final conjunto.

    1. Cada grupo é ajustado sozinho (fit_group), com as suas caixas.
    2. Ajuste conjunto de todas as caixas, a partir desses resultados: cada ponto
       só pode ser explicado pelas caixas do seu grupo, mas a penalização de
       sobreposição abrange todas. Sem isto, duas caixas encostadas mas em
       grupos diferentes (Nível 4) crescem uma para dentro da outra pela face
       que partilham, que não tem pontos.
    Devolve um FitResult com todas as caixas.
    """
    fit = params.fitting
    start = time.perf_counter()
    counts = boxes_per_group([len(c) for c in segmentation.clusters], num_boxes)
    from saviboxes.segmentation import chromaticity
    colors = segmentation.cluster_colors or [None] * len(segmentation.clusters)
    group_results, group_points, group_chroma = [], [], []
    for points, point_colors, count in zip(segmentation.clusters, colors, counts):
        if count == 0:
            continue
        result = fit_group(points, count, fit, point_colors)
        log.info("Grupo de %d pontos -> %d caixa(s): custo %.4f (%s) %.1f s",
                 len(points), count, result.cost, result.initialization, result.seconds)
        group_results.append(result)
        keep = voxel_downsample(points, fit.voxel_size, return_indices=True)
        group_points.append(points[keep])
        group_chroma.append(None if result.box_chroma is None else chromaticity(point_colors[keep]))
    if not group_results:
        raise RuntimeError("Não há grupos de pontos para ajustar")

    boxes = [b for r in group_results for b in r.boxes]
    box_groups = [g for g, r in enumerate(group_results) for _ in r.boxes]
    history = merge_histories([r.history for r in group_results])
    if len(group_results) > 1:
        # O ajuste conjunto parte das estimativas INICIAIS vencedoras de cada grupo
        # (history[0]) e não das caixas já ajustadas: sozinho, cada grupo pode ter
        # crescido para dentro do vizinho, e desfazer isso cai em mínimos locais.
        boxes = [b for r in group_results for b in r.history[0]]
        history = [boxes]
        points = np.vstack(group_points)
        point_groups = np.concatenate([np.full(len(p), g) for g, p in enumerate(group_points)])
        use_color = all(r.box_chroma is not None for r in group_results)
        point_chroma = np.vstack(group_chroma) if use_color else None
        box_chroma = np.vstack([r.box_chroma for r in group_results]) if use_color else None
        boxes, cost, joint_history = optimize_boxes(points, boxes, fit, point_groups, box_groups,
                                                    point_chroma, box_chroma)
        history += joint_history
        log.info("Ajuste conjunto de %d caixas: custo %.4f", len(boxes), cost)
    else:
        cost = group_results[0].cost
    return FitResult(boxes, cost, "+".join(r.initialization for r in group_results),
                     history, time.perf_counter() - start)


def merge_histories(histories):
    """Junta as evoluções de vários grupos em quadros com todas as caixas."""
    length = max((len(h) for h in histories), default=0)
    return [[b for h in histories if h for b in h[min(t, len(h) - 1)]] for t in range(length)]


def fit_boxes(segmentation, num_boxes, params, initial_boxes=None):
    """Interface usada pelo pipeline: lista de BoxEstimate (source="optimization").

    `initial_boxes` (as bounding boxes) não é usado: as estimativas iniciais
    vêm de candidate_initializations, que ignora os pontos extremos. Fica no
    argumento para o pipeline poder passar as bbox se se quiser experimentar.
    """
    result = fit_segmentation(segmentation, num_boxes, params)
    return table_boxes_to_estimates(result.boxes, segmentation.T_camera0_table, "optimization")
