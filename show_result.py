#!/usr/bin/env python3
"""
Mostra um result.json JÁ CALCULADO, sem voltar a correr o pipeline.

    ./show_result.py --scene <cena> --result results_dia/<cena>/result.json
    ./show_result.py --scene <cena> --result <...> --save_dir results_dia/<cena> --no_window
    ./show_result.py --scene <cena> --result <...> --with_gt        # cenas de desenvolvimento

O que faz:
  1. Junta as nuvens das câmaras com as poses do result.json (alguns segundos):
     é a nuvem agregada que o sistema estimou, sem registar de novo.
  2. Janela 3D (Open3D): nuvem com as cores reais, eixos de cada câmara e as
     caixas estimadas, uma cor por caixa (e as verdadeiras a cinzento, com --with_gt).
  3. Com --save_dir, grava duas imagens, que vão no commit e se veem no GitHub:
       - imagens.png: as fotografias das câmaras com as caixas projetadas por cima.
         Mostra ao mesmo tempo o registo (as caixas batem certo em TODAS as
         câmaras?) e o ajuste (as arestas coincidem com as da caixa?);
       - vista.png: a nuvem agregada vista de cima e de lado, com as caixas.

O referencial "da mesa" das vistas vem das próprias caixas estimadas: o eixo z
de todas as caixas é a normal da mesa, e a base mais baixa é a altura do tampo.
Assim não é preciso voltar a segmentar.

Este script é de VISUALIZAÇÃO: não estima nada. Com --with_gt lê o ground
truth (como o evaluate.py), só para desenhar as caixas verdadeiras.
"""

import argparse
import logging
import sys
from pathlib import Path

import numpy as np

from saviboxes.geometry import box_params_to_transform, invert_transform
from saviboxes.result_io import load_result
from saviboxes.scene_io import load_scene

# Uma cor por caixa, sempre pela mesma ordem (hex, para o matplotlib; o OpenCV usa BGR).
BOX_COLORS = ("#257de0", "#f47230", "#00b894", "#d6336c", "#7950f2", "#e0a800", "#1aa3b8", "#8c6d1f")
GT_COLOR = "#404040"
DISPLAY_VOXEL = 0.005          # m, nuvem das vistas e da janela 3D
EDGE_SAMPLES = 40              # pontos por aresta ao projetar (para cortar o que fica atrás da câmara)
MIN_DEPTH = 0.05               # m, pontos mais perto da câmara do que isto não se desenham
MONTAGE_COLUMNS = 4
MONTAGE_SCALE = 0.5            # cada fotografia a metade do tamanho
VIEW_MARGIN = 0.35             # m, quanto da mesa se mostra à volta das caixas
MAX_PLOTTED_POINTS = 80000
LINE_WIDTH_PX = 2

# Arestas de uma caixa, como pares de índices dos 8 cantos de box_corners_local.
BOX_EDGES = ((0, 1), (1, 3), (3, 2), (2, 0), (4, 5), (5, 7), (7, 6), (6, 4), (0, 4), (1, 5), (2, 6), (3, 7))


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Mostra um result.json já calculado")
    parser.add_argument("--scene", required=True, help="pasta da cena")
    parser.add_argument("--result", default=None, help="result.json (por omissão: <cena>/result.json)")
    parser.add_argument("--save_dir", default=None, help="grava imagens.png e vista.png nesta pasta")
    parser.add_argument("--no_window", action="store_true", help="não abre a janela 3D")
    parser.add_argument("--with_gt", action="store_true",
                        help="desenha também as caixas verdadeiras (só cenas com ground_truth.json)")
    return parser.parse_args(argv)


# ---------------------------------------------------------------------------
# Leitura do resultado
# ---------------------------------------------------------------------------

def read_result(path):
    """result.json -> ({imagem: T_camera0_camera}, [(T_camera0_box, (L, W, H))])."""
    data = load_result(path)
    poses = {c["image"]: np.array(c["T_camera0_camera"], dtype=float) for c in data["cameras"]}
    boxes = [(np.array(b["T_camera0_box"], dtype=float), (b["length"], b["width"], b["height"]))
             for b in data["boxes"]]
    return poses, boxes


def ground_truth_boxes_camera0(scene_folder):
    """Caixas verdadeiras no referencial da camera0, no mesmo formato (T, dims)."""
    from evaluation.ground_truth import load_ground_truth
    gt = load_ground_truth(scene_folder)
    T_camera0_world = invert_transform(gt.T_world_camera0)
    return [(T_camera0_world @ box_params_to_transform(b), (b.length, b.width, b.height)) for b in gt.boxes]


def box_corners_local(dims):
    """8 cantos de uma caixa no seu referencial: índice = 4*z + 2*y + x (bits)."""
    half = np.asarray(dims) / 2
    return np.array([[sx * half[0], sy * half[1], sz * half[2]]
                     for sz in (-1, 1) for sy in (-1, 1) for sx in (-1, 1)])


def box_corners(T, dims):
    """8 cantos da caixa no referencial onde T está escrita."""
    local = box_corners_local(dims)
    return local @ T[:3, :3].T + T[:3, 3]


# ---------------------------------------------------------------------------
# Fotografias com as caixas projetadas
# ---------------------------------------------------------------------------

def hex_to_bgr(color):
    color = color.lstrip("#")
    r, g, b = (int(color[k:k + 2], 16) for k in (0, 2, 4))
    return (b, g, r)


def project_points(points_camera, intrinsics):
    """Pontos no referencial da câmara -> píxeis (u, v). Modelo pinhole: u = fx·x/z + cx."""
    z = points_camera[:, 2]
    u = intrinsics["fx"] * points_camera[:, 0] / z + intrinsics["cx"]
    v = intrinsics["fy"] * points_camera[:, 1] / z + intrinsics["cy"]
    return np.stack([u, v], axis=1)


def draw_box_on_image(image, T_camera_box, dims, intrinsics, color_bgr):
    """Desenha as 12 arestas da caixa. Cada aresta é amostrada para não desenhar o que fica atrás da câmara."""
    import cv2
    corners = box_corners(T_camera_box, dims)
    t = np.linspace(0, 1, EDGE_SAMPLES)[:, None]
    for a, b in BOX_EDGES:
        samples = corners[a] + t * (corners[b] - corners[a])
        visible = samples[:, 2] > MIN_DEPTH
        pixels = project_points(samples, intrinsics)
        for k in range(EDGE_SAMPLES - 1):
            if visible[k] and visible[k + 1]:
                p, q = pixels[k], pixels[k + 1]
                if np.all(np.abs(np.r_[p, q]) < 1e5):
                    cv2.line(image, tuple(int(round(x)) for x in p), tuple(int(round(x)) for x in q),
                             color_bgr, LINE_WIDTH_PX, cv2.LINE_AA)


def camera_montage(scene, poses, boxes, gt_boxes=()):
    """Todas as fotografias, com as caixas estimadas (e verdadeiras) projetadas por cima."""
    import cv2
    tiles = []
    for name in scene.image_names:
        image = scene.load_rgb(name)
        if name in poses:
            T_camera_camera0 = invert_transform(poses[name])
            for T, dims in gt_boxes:
                draw_box_on_image(image, T_camera_camera0 @ T, dims, scene.intrinsics, hex_to_bgr(GT_COLOR))
            for k, (T, dims) in enumerate(boxes):
                color = hex_to_bgr(BOX_COLORS[k % len(BOX_COLORS)])
                draw_box_on_image(image, T_camera_camera0 @ T, dims, scene.intrinsics, color)
        cv2.putText(image, name, (12, 36), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 4, cv2.LINE_AA)
        cv2.putText(image, name, (12, 36), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 0, 0), 2, cv2.LINE_AA)
        tiles.append(cv2.resize(image, None, fx=MONTAGE_SCALE, fy=MONTAGE_SCALE, interpolation=cv2.INTER_AREA))
    rows = []
    for start in range(0, len(tiles), MONTAGE_COLUMNS):
        row = tiles[start:start + MONTAGE_COLUMNS]
        row += [np.full_like(tiles[0], 255)] * (MONTAGE_COLUMNS - len(row))
        rows.append(np.hstack(row))
    return np.vstack(rows)


# ---------------------------------------------------------------------------
# Vistas de cima e de lado
# ---------------------------------------------------------------------------

def frame_from_boxes(boxes):
    """T_camera0_view: z = eixo z médio das caixas (normal da mesa), origem no tampo por baixo das caixas.

    O x da vista é o x da camera0 projetado no plano da mesa, para a vista de
    cima ficar orientada como a camera0 vê a cena.
    """
    z = np.mean([T[:3, 2] for T, _ in boxes], axis=0)
    z /= np.linalg.norm(z)
    x = np.array([1.0, 0.0, 0.0]) - z * z[0]
    if np.linalg.norm(x) < 1e-6:
        x = np.array([0.0, 0.0, 1.0]) - z * z[2]
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    centers = np.array([T[:3, 3] for T, _ in boxes])
    table_height = min(T[:3, 3] @ z - dims[2] / 2 for T, dims in boxes)
    origin = centers.mean(axis=0)
    origin += (table_height - origin @ z) * z
    T = np.eye(4)
    T[:3, 0], T[:3, 1], T[:3, 2], T[:3, 3] = x, y, z, origin
    return T


def to_view(points, T_camera0_view):
    T_view_camera0 = invert_transform(T_camera0_view)
    return points @ T_view_camera0[:3, :3].T + T_view_camera0[:3, 3]


def draw_view(ax, points, colors, boxes, gt_boxes, T_camera0_view, axes, title):
    """Uma vista 2D (axes = (0, 1) de cima, (0, 2) de lado) com as caixas por cima da nuvem."""
    ax.scatter(points[:, axes[0]], points[:, axes[1]], c=colors, s=0.4, linewidths=0)
    for T, dims in gt_boxes:
        draw_box_outline(ax, to_view(box_corners(T, dims), T_camera0_view), axes, GT_COLOR, "--", 1.2)
    for k, (T, dims) in enumerate(boxes):
        draw_box_outline(ax, to_view(box_corners(T, dims), T_camera0_view), axes,
                         BOX_COLORS[k % len(BOX_COLORS)], "-", 1.8)
    ax.set_title(title, fontsize=10, loc="left")
    ax.set_xlabel("m", fontsize=8)
    ax.set_aspect("equal", adjustable="datalim")
    ax.tick_params(labelsize=7)


def draw_box_outline(ax, corners, axes, color, style, width):
    for a, b in BOX_EDGES:
        ax.plot(corners[[a, b], axes[0]], corners[[a, b], axes[1]], style, color=color, lw=width)


def views_figure(cloud, boxes, gt_boxes, scene_name):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    T_camera0_view = frame_from_boxes(boxes)
    points = to_view(np.asarray(cloud.points), T_camera0_view)
    colors = np.asarray(cloud.colors)
    corners = np.vstack([to_view(box_corners(T, d), T_camera0_view) for T, d in boxes])
    reach = np.abs(corners[:, :2]).max() + VIEW_MARGIN
    keep = ((np.abs(points[:, 0]) < reach) & (np.abs(points[:, 1]) < reach)
            & (points[:, 2] > -0.03) & (points[:, 2] < corners[:, 2].max() + 0.1))
    points, colors = points[keep], colors[keep]
    if len(points) > MAX_PLOTTED_POINTS:
        idx = np.random.default_rng(0).choice(len(points), MAX_PLOTTED_POINTS, replace=False)
        points, colors = points[idx], colors[idx]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), gridspec_kw={"width_ratios": [1, 1.2]})
    draw_view(axes[0], points, colors, boxes, gt_boxes, T_camera0_view, (0, 1), "De cima")
    draw_view(axes[1], points, colors, boxes, gt_boxes, T_camera0_view, (0, 2), "De lado (altura acima da mesa)")
    legend = [plt.Line2D([], [], color=BOX_COLORS[k % len(BOX_COLORS)], lw=2,
                         label=f"caixa {k}: {d[0]:.3f} × {d[1]:.3f} × {d[2]:.3f} m")
              for k, (_, d) in enumerate(boxes)]
    if gt_boxes:
        legend.append(plt.Line2D([], [], color=GT_COLOR, lw=1.2, ls="--", label="verdadeiras"))
    fig.legend(handles=legend, loc="lower center", ncol=min(len(legend), 3), fontsize=8, frameon=False)
    fig.suptitle(f"{scene_name}: nuvem agregada com as poses estimadas e as caixas do result.json", fontsize=11)
    fig.tight_layout(rect=(0, 0.08, 1, 0.95))
    return fig


# ---------------------------------------------------------------------------
# Janela 3D
# ---------------------------------------------------------------------------

def show_window(cloud, poses, boxes, gt_boxes, scene_name):
    import open3d as o3d
    from saviboxes.visualization import camera_frames
    geometries = [cloud] + camera_frames(poses)
    for (T, dims), color in [(b, GT_COLOR) for b in gt_boxes] + \
            [(b, BOX_COLORS[k % len(BOX_COLORS)]) for k, b in enumerate(boxes)]:
        lines = o3d.geometry.LineSet()
        lines.points = o3d.utility.Vector3dVector(box_corners(T, dims))
        lines.lines = o3d.utility.Vector2iVector(BOX_EDGES)
        rgb = np.array(hex_to_bgr(color)[::-1]) / 255
        lines.colors = o3d.utility.Vector3dVector(np.tile(rgb, (len(BOX_EDGES), 1)))
        geometries.append(lines)
    o3d.visualization.draw_geometries(geometries, window_name=f"{scene_name}: resultado guardado")


def main(argv=None):
    args = parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="[%(levelname)s] %(message)s")
    scene_folder = Path(args.scene)
    result_path = Path(args.result) if args.result else scene_folder / "result.json"
    scene = load_scene(scene_folder)
    poses, boxes = read_result(result_path)
    gt_boxes = ground_truth_boxes_camera0(scene_folder) if args.with_gt else []

    from saviboxes.registration import aggregate_point_clouds
    missing = [n for n in scene.image_names if n not in poses]
    if missing:
        print(f"AVISO: o result.json não tem pose para {missing}; essas nuvens ficam de fora")
        scene.image_names = [n for n in scene.image_names if n in poses]
    cloud, _ = aggregate_point_clouds(scene, poses, voxel_size=DISPLAY_VOXEL)

    if args.save_dir:
        import cv2
        save_dir = Path(args.save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(save_dir / "imagens.png"), camera_montage(scene, poses, boxes, gt_boxes))
        fig = views_figure(cloud, boxes, gt_boxes, scene_folder.name)
        fig.savefig(save_dir / "vista.png", dpi=110)
        print(f"Gravado: {save_dir / 'imagens.png'} e {save_dir / 'vista.png'}")
    if not args.no_window:
        show_window(cloud, poses, boxes, gt_boxes, scene_folder.name)
    return 0


if __name__ == "__main__":
    sys.exit(main())
