"""
Parte 3 - Método base: bounding box orientada do Open3D (só para comparação).

Para cada grupo da segmentação:
  1. remoção estatística de outliers (tratar o método de forma justa: um só
     ponto solto alarga a caixa);
  2. get_oriented_bounding_box() (orientação por PCA do invólucro convexo) ou
     get_minimal_oriented_bounding_box() (menor volume), conforme params.bbox.method;
  3. conversão para a convenção da caixa: o eixo da OBB mais alinhado com o z
     da mesa passa a ser a altura; os outros dois dão o comprimento, a largura
     e o yaw (ângulo do primeiro deles em planta).

Limitações (que o ajuste por otimização resolve):
  - uma caixa por grupo: caixas da mesma cor em contacto (Nível 3) ficam
    numa só caixa grande;
  - usa os pontos extremos: o ruído e os flying pixels nas arestas alargam-na;
  - nada obriga o z da OBB a ser vertical: com poucos pontos ou formas
    alongadas, a PCA inclina a caixa, e a conversão para z vertical deixa as
    dimensões medidas ao longo de eixos inclinados.
"""

import numpy as np

from saviboxes.geometry import BoxParams


def obb_to_box_params(center, R, extent):
    """OrientedBoundingBox (center, R, extent) -> BoxParams com z vertical (referencial da mesa)."""
    up = int(np.argmax(np.abs(R[2, :])))            # eixo da OBB mais vertical
    horizontal = [k for k in range(3) if k != up]
    first_axis = R[:, horizontal[0]]
    yaw = float(np.arctan2(first_axis[1], first_axis[0]))
    height = float(extent[up])
    return BoxParams(x=float(center[0]), y=float(center[1]), z=float(center[2] - height / 2),
                     yaw=yaw, length=float(extent[horizontal[0]]), width=float(extent[horizontal[1]]),
                     height=height)


def bounding_box_of_points(points, params):
    """Caixa (BoxParams, referencial da mesa) de um grupo de pontos, pela OBB do Open3D."""
    import open3d as o3d
    cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points))
    cloud, _ = cloud.remove_statistical_outlier(params.outlier_nb_neighbors, params.outlier_std_ratio)
    if params.method == "minimal":
        obb = cloud.get_minimal_oriented_bounding_box()
    else:
        obb = cloud.get_oriented_bounding_box()
    return obb_to_box_params(np.asarray(obb.center), np.asarray(obb.R), np.asarray(obb.extent))


def bounding_boxes(segmentation, num_boxes, params):
    """Uma caixa por grupo (os num_boxes maiores), em BoxParams no referencial da mesa."""
    return [bounding_box_of_points(points, params.bbox) for points in segmentation.clusters[:num_boxes]]


def fit_bounding_boxes(segmentation, num_boxes, params):
    """Interface usada pelo pipeline: lista de BoxEstimate (source="bbox")."""
    from saviboxes.fitting import table_boxes_to_estimates
    return table_boxes_to_estimates(bounding_boxes(segmentation, num_boxes, params),
                                    segmentation.T_camera0_table, "bbox")
