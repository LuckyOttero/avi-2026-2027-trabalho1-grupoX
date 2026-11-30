"""
Parte 1 - Registo das câmaras (POR IMPLEMENTAR).

Plano (enunciado):
  1. Pré-processamento: filtrar, downsampling, normais;
  2. Estimativa inicial: features 2D (Parte 04) -> pares 3D pelas nuvens,
     ou features 3D; transformação estimada de forma robusta (RANSAC);
  3. ICP com a nuvem COMPLETA (mesa e fundo incluídos);
  4. Agregação das nuvens com a resolução original.
"""


def register_cameras(scene, params):
    """Estima a pose de cada câmara em relação à camera0.

    Args:
        scene: saviboxes.scene_io.Scene
        params: saviboxes.parameters.Parameters

    Returns:
        dict {nome_imagem: T_camera0_camera (np.ndarray 4x4)}, com a identidade
        para a camera0.
    """
    raise NotImplementedError("Parte 1 (registo) ainda não implementada")
