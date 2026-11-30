"""
Leitura de uma cena no formato do enunciado:

    scene/
        point_clouds/000.ply   # nuvem com cor, no referencial da câmara que a adquiriu
        rgb/000.png
        intrinsics.json
        ground_truth.json      # NÃO é lido aqui (só para avaliação)
        config.json            # NÃO é lido aqui (só para avaliação)

Este módulo é a única porta de entrada dos dados no pipeline, por isso é aqui
que se garante que o ground_truth.json e o config.json nunca são usados para
estimar: o `Scene` simplesmente não tem forma de os abrir.

O Open3D e o OpenCV só são importados dentro das funções que precisam deles.
Assim, listar as imagens (que é o que o result.json de recurso precisa)
funciona mesmo que uma dessas bibliotecas falhe.
"""

import json
from dataclasses import dataclass, field
from pathlib import Path

POINT_CLOUD_DIR = "point_clouds"
RGB_DIR = "rgb"
INTRINSICS_FILE = "intrinsics.json"

# Ficheiros que o pipeline de estimação está proibido de abrir.
FORBIDDEN_FILES = ("ground_truth.json", "config.json")

# Nome da imagem que define o referencial camera0 (enunciado: imagem 000).
CAMERA0_NAME = "000"


@dataclass
class Scene:
    folder: Path
    image_names: list                       # ex.: ["000", "001", ...], ordenados
    intrinsics: dict = field(default_factory=dict)   # fx, fy, cx, cy, width, height
    _cloud_cache: dict = field(default_factory=dict, repr=False)

    @property
    def camera0_name(self):
        """A câmara de referência: "000" se existir, senão a primeira da lista."""
        if CAMERA0_NAME in self.image_names:
            return CAMERA0_NAME
        return self.image_names[0]

    def point_cloud_path(self, image_name):
        return self.folder / POINT_CLOUD_DIR / f"{image_name}.ply"

    def rgb_path(self, image_name):
        return self.folder / RGB_DIR / f"{image_name}.png"

    def load_point_cloud(self, image_name):
        """Nuvem de pontos (open3d.geometry.PointCloud) da imagem, no referencial da sua câmara.

        Cada ficheiro é lido uma só vez (o registo e a agregação usam as mesmas
        nuvens). Devolve sempre uma CÓPIA, para que quem a transforma não
        estrague a versão guardada.
        """
        import open3d as o3d
        if image_name not in self._cloud_cache:
            path = self.point_cloud_path(image_name)
            cloud = o3d.io.read_point_cloud(str(path))
            if cloud.is_empty():
                raise IOError(f"Nuvem vazia ou ilegível: {path}")
            self._cloud_cache[image_name] = cloud
        return o3d.geometry.PointCloud(self._cloud_cache[image_name])

    def load_rgb(self, image_name):
        """Imagem a cores (BGR, como o OpenCV a lê)."""
        import cv2
        path = self.rgb_path(image_name)
        image = cv2.imread(str(path))
        if image is None:
            raise IOError(f"Imagem ilegível: {path}")
        return image


def list_image_names(scene_folder):
    """Nomes das imagens da cena (sem extensão), a partir das nuvens e das imagens.

    Usa a união das duas pastas: se faltar um .ply ou um .png, a câmara continua
    a aparecer no result.json. Devolve lista vazia se a pasta não existir.
    """
    folder = Path(scene_folder)
    names = {p.stem for p in (folder / POINT_CLOUD_DIR).glob("*.ply")}
    names |= {p.stem for p in (folder / RGB_DIR).glob("*.png")}
    return sorted(names)


def load_scene(scene_folder):
    """Lê a lista de imagens e os intrínsecos. As nuvens são lidas só quando precisas."""
    folder = Path(scene_folder)
    if not folder.is_dir():
        raise FileNotFoundError(f"A pasta da cena não existe: {folder}")

    image_names = list_image_names(folder)
    if not image_names:
        raise FileNotFoundError(f"Não há imagens nem nuvens em {folder}")

    intrinsics = {}
    intrinsics_path = folder / INTRINSICS_FILE
    if intrinsics_path.exists():
        with open(intrinsics_path) as f:
            intrinsics = json.load(f)

    return Scene(folder=folder, image_names=image_names, intrinsics=intrinsics)
