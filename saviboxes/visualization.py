"""
Visualização (janelas do Open3D).

Nota: as funções que mostram o ground truth recebem-no como argumento (vindo
de evaluation/); este módulo nunca lê o ground_truth.json.
"""

import numpy as np

# Uma cor por câmara (paleta "tab10" do matplotlib, RGB em [0, 1]).
CAMERA_COLORS = np.array([
    [0.12, 0.47, 0.71], [1.00, 0.50, 0.05], [0.17, 0.63, 0.17], [0.84, 0.15, 0.16],
    [0.58, 0.40, 0.74], [0.55, 0.34, 0.29], [0.89, 0.47, 0.76], [0.50, 0.50, 0.50],
    [0.74, 0.74, 0.13], [0.09, 0.75, 0.81]])

ESTIMATED_COLOR = [1.0, 0.55, 0.0]     # laranja
GROUND_TRUTH_COLOR = [0.1, 0.35, 0.9]  # azul
CAMERA_FRAME_SIZE = 0.1                # m, tamanho dos eixos desenhados em cada câmara
DISPLAY_VOXEL = 0.005                  # m, só para a visualização ficar fluida


def camera_frames(poses, size=CAMERA_FRAME_SIZE):
    """Eixos (x vermelho, y verde, z azul) de cada câmara, no referencial da camera0."""
    import open3d as o3d
    frames = []
    for T in poses.values():
        frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=size)
        frame.transform(T)
        frames.append(frame)
    return frames


def aggregated_cloud_for_display(scene, poses, color_by="rgb", voxel_size=DISPLAY_VOXEL):
    """Nuvem agregada, com a cor do píxel ("rgb") ou com uma cor por câmara ("camera")."""
    import open3d as o3d
    from saviboxes.registration import aggregate_point_clouds
    cloud, camera_ids = aggregate_point_clouds(scene, poses)
    if color_by == "camera":
        cloud.colors = o3d.utility.Vector3dVector(CAMERA_COLORS[camera_ids % len(CAMERA_COLORS)])
    return cloud.voxel_down_sample(voxel_size) if voxel_size else cloud


def show_aggregated_cloud(scene, poses, color_by="rgb", title="Nuvem agregada"):
    """Mostra a nuvem agregada e os referenciais das câmaras."""
    import open3d as o3d
    cloud = aggregated_cloud_for_display(scene, poses, color_by)
    o3d.visualization.draw_geometries([cloud, *camera_frames(poses)], window_name=title)


def show_registration_vs_ground_truth(scene, estimated_poses, ground_truth_poses,
                                      title="Registo: estimado (laranja) vs verdadeiro (azul)"):
    """Sobrepõe a nuvem agregada com as poses estimadas à agregada com as verdadeiras."""
    import open3d as o3d
    estimated = aggregated_cloud_for_display(scene, estimated_poses)
    estimated.paint_uniform_color(ESTIMATED_COLOR)
    true = aggregated_cloud_for_display(scene, ground_truth_poses)
    true.paint_uniform_color(GROUND_TRUTH_COLOR)
    o3d.visualization.draw_geometries([estimated, true], window_name=title)


BACKGROUND_COLOR = [0.6, 0.6, 0.6]     # cinzento: tudo o que não é objeto
TABLE_FRAME_SIZE = 0.2                 # m


def show_segmentation(segmentation, title="Segmentação: objetos a cores, resto a cinzento"):
    """Nuvem da região de interesse a cinzento, cada objeto com uma cor e o referencial da mesa."""
    import open3d as o3d
    cloud = o3d.geometry.PointCloud(segmentation.cloud)
    colors = np.tile(BACKGROUND_COLOR, (len(cloud.points), 1))
    for k, indices in enumerate(segmentation.cluster_indices):
        colors[indices] = CAMERA_COLORS[k % len(CAMERA_COLORS)]
    cloud.colors = o3d.utility.Vector3dVector(colors)
    frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=TABLE_FRAME_SIZE)
    frame.transform(segmentation.T_camera0_table)
    o3d.visualization.draw_geometries([cloud, frame], window_name=title)
