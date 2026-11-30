"""
Funções geométricas partilhadas pelo pipeline e pela avaliação.

Convenções (iguais às do enunciado):
  - T_A_B é uma matriz 4x4 que transforma pontos de B para A: p_A = T_A_B @ p_B.
    As 3 primeiras colunas são os eixos de B escritos em A; a 4ª é a origem de B em A.
  - Referencial da caixa: origem no centro, x ao longo de `length`,
    y ao longo de `width`, z ao longo de `height`, a apontar para cima.
  - Parâmetros "de mesa" de uma caixa: (x, y, z, yaw, length, width, height),
    escritos num referencial com z perpendicular à mesa e a apontar para cima.
    `z` é a altura da BASE da caixa, por isso o centro fica a z + height/2.

Usar sempre estas funções (e nunca reescrever as contas noutro sítio) garante
que o pipeline e a avaliação seguem exatamente a mesma convenção.
"""

from dataclasses import dataclass

import numpy as np


# ---------------------------------------------------------------------------
# Transformações homogéneas
# ---------------------------------------------------------------------------

def make_transform(rotation, translation):
    """Constrói a matriz 4x4 a partir de uma rotação 3x3 e de uma translação (3,)."""
    T = np.eye(4)
    T[:3, :3] = np.asarray(rotation, dtype=float)
    T[:3, 3] = np.asarray(translation, dtype=float).reshape(3)
    return T


def invert_transform(T):
    """Inversa de uma transformação rígida: T_B_A = inv(T_A_B).

    Usa R^T em vez de np.linalg.inv: é exato para rotações e mais estável.
    """
    R = T[:3, :3]
    t = T[:3, 3]
    return make_transform(R.T, -R.T @ t)


def rotation_z(angle_rad):
    """Matriz de rotação 3x3 de `angle_rad` em torno do eixo z."""
    c, s = np.cos(angle_rad), np.sin(angle_rad)
    return np.array([[c, -s, 0.0],
                     [s, c, 0.0],
                     [0.0, 0.0, 1.0]])


def rotation_angle_deg(R_a, R_b):
    """Ângulo (graus) da rotação relativa R_a^T R_b.

    É a métrica pedida no enunciado para o erro de rotação das câmaras.
    Usa a fórmula do traço: cos(theta) = (trace(R) - 1) / 2. O clip evita
    NaN quando, por arredondamentos, o valor sai ligeiramente de [-1, 1].
    """
    R_rel = np.asarray(R_a).T @ np.asarray(R_b)
    cos_theta = (np.trace(R_rel) - 1.0) / 2.0
    return float(np.degrees(np.arccos(np.clip(cos_theta, -1.0, 1.0))))


def wrap_angle_deg(angle_deg):
    """Coloca um ângulo em graus no intervalo [-180, 180)."""
    return (angle_deg + 180.0) % 360.0 - 180.0


# ---------------------------------------------------------------------------
# Caixas
# ---------------------------------------------------------------------------

@dataclass
class BoxParams:
    """Caixa descrita por parâmetros num referencial com z vertical (mesa ou mundo).

    Todas as distâncias em metros; yaw em radianos.
    """
    x: float        # centro da caixa (x)
    y: float        # centro da caixa (y)
    z: float        # altura da BASE da caixa acima do plano z = 0
    yaw: float      # rotação em torno de z (radianos)
    length: float   # dimensão ao longo do eixo x da caixa
    width: float    # dimensão ao longo do eixo y da caixa
    height: float   # dimensão ao longo do eixo z da caixa

    @property
    def center(self):
        """Centro 3D da caixa (o z do centro é a base + metade da altura)."""
        return np.array([self.x, self.y, self.z + self.height / 2.0])

    @property
    def volume(self):
        return self.length * self.width * self.height


def box_params_to_transform(box):
    """BoxParams (num referencial F com z vertical) -> T_F_box (4x4)."""
    return make_transform(rotation_z(box.yaw), box.center)


def transform_to_box_params(T_F_box, length, width, height):
    """T_F_box (4x4) + dimensões -> BoxParams no referencial F (com z vertical).

    O yaw é tirado da projeção do eixo x da caixa no plano xy de F. Se a caixa
    estiver ligeiramente inclinada (z da caixa não exatamente vertical), a
    inclinação é ignorada aqui; pode ser medida com `tilt_angle_deg`.
    """
    R = T_F_box[:3, :3]
    center = T_F_box[:3, 3]
    yaw = float(np.arctan2(R[1, 0], R[0, 0]))
    return BoxParams(x=float(center[0]), y=float(center[1]),
                     z=float(center[2] - height / 2.0), yaw=yaw,
                     length=float(length), width=float(width), height=float(height))


def tilt_angle_deg(T_F_box):
    """Ângulo (graus) entre o eixo z da caixa e o eixo z de F (0 = caixa vertical)."""
    z_axis = T_F_box[:3, 2]
    cos_tilt = z_axis[2] / np.linalg.norm(z_axis)
    return float(np.degrees(np.arccos(np.clip(cos_tilt, -1.0, 1.0))))


def box_corners_xy(box):
    """Os 4 cantos do retângulo da caixa vista de cima, em F (array 4x2)."""
    half_l, half_w = box.length / 2.0, box.width / 2.0
    local = np.array([[half_l, half_w], [-half_l, half_w],
                      [-half_l, -half_w], [half_l, -half_w]])
    R2 = rotation_z(box.yaw)[:2, :2]
    return local @ R2.T + np.array([box.x, box.y])
