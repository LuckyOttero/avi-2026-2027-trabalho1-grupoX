#!/usr/bin/env python3
"""
Gera as figuras do README (docs/*.png), a partir das cenas com ground truth.

    ./analysis/make_figures.py --scenes_dir <pasta> [--only registo segmentacao ajuste evolucao iou]
                               [--summary results/summary.json]

Figuras (todas vistas 2D em matplotlib, para poderem ir para o README):
  registo      erro de cada câmara (cadeia vs grafo de poses) e um corte vertical
               da nuvem agregada através de uma caixa, com as poses verdadeiras e
               com as estimadas (mostra as superfícies "duplicadas");
  segmentacao  vista de cima da mesa: clustering euclidiano sozinho e depois da cor;
  ajuste       vista de cima: caixas verdadeiras, bounding box e otimização (Nível 3 e 4);
  evolucao     evolução do ajuste (caixas ao longo das iterações + distância mediana);
  iou          IoU 3D por cena do sistema completo, lido do summary.json do runner.

As figuras de segmentação e de ajuste usam as poses VERDADEIRAS, para isolar
essas etapas (como nas tabelas do README). Este script é de análise: pode ler o
ground truth, ao contrário do pipeline (saviboxes/).
"""

import argparse
import json
import logging
import sys
from pathlib import Path

REPO_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_DIR))

import matplotlib  # noqa: E402
import matplotlib.ticker  # noqa: E402

matplotlib.use("Agg")  # sem janelas: só escreve os PNG
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from evaluation.ground_truth import ground_truth_boxes_in_frame, load_ground_truth  # noqa: E402
from evaluation.metrics import camera_errors  # noqa: E402
from saviboxes.baseline_bbox import bounding_boxes  # noqa: E402
from saviboxes.fitting import fit_segmentation, point_residuals  # noqa: E402
from saviboxes.geometry import box_corners_xy, invert_transform  # noqa: E402
from saviboxes.parameters import load_parameters  # noqa: E402
from saviboxes.registration import aggregate_point_clouds, propagate_poses, register_scene  # noqa: E402
from saviboxes.scene_io import load_scene  # noqa: E402
from saviboxes.segmentation import segment_objects  # noqa: E402

FIGURES = ("registo", "segmentacao", "ajuste", "evolucao", "iou")

# Cores (paleta categórica validada para daltonismo; as 3 primeiras distinguem-se
# todas entre si, por isso nunca se usam mais de 3 séries por gráfico).
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
SERIES = (BLUE, ORANGE, AQUA)
INK, INK_LIGHT = "#191919", "#666666"      # texto, caixas verdadeiras
POINTS_GRAY, TABLE_GRAY = "#9c9c9c", "#d9d9d9"
BLUE_RAMP = ("#84b9f3", "#338ced", "#1b64be", "#0e3d7e")  # sequencial: claro -> escuro

DPI = 130
MAX_POINTS_PLOTTED = 6000   # subamostragem dos pontos nos gráficos (só visual)

# Cenas usadas em cada figura (as do enunciado + as extra de scene_configs/)
REGISTRATION_SCENE = "level_4"
SEGMENTATION_SCENE = "level_4"
FITTING_SCENES = ("level_3_rotated", "level_3_widths", "level_3_stacked",
                  "level_3_three", "level_3_aligned", "level_4_mixed")
EVOLUTION_SCENE = "level_3_rotated"
SLICE_HALF_WIDTH = 0.003    # corte vertical: pontos a menos de 3 mm do plano y = y da caixa
SLICE_MARGIN = 0.04         # e até 4 cm para lá das faces da caixa
CORNER_ZOOM_MM = (45, 45)   # zoom no canto de cima: 45 mm para dentro e 45 mm para baixo


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Figuras do README")
    parser.add_argument("--scenes_dir", required=True)
    parser.add_argument("--only", nargs="*", choices=FIGURES, default=list(FIGURES))
    parser.add_argument("--summary", default=str(REPO_DIR / "results" / "summary.json"))
    parser.add_argument("--output_dir", default=str(REPO_DIR / "docs"))
    parser.add_argument("--params", default=None)
    return parser.parse_args(argv)


# ---------------------------------------------------------------------------
# Auxiliares de desenho
# ---------------------------------------------------------------------------

def subsample(points, max_points=MAX_POINTS_PLOTTED, seed=0):
    """Índices de uma subamostra aleatória (só para os gráficos não ficarem pesados)."""
    if len(points) <= max_points:
        return np.arange(len(points))
    return np.random.default_rng(seed).choice(len(points), max_points, replace=False)


def draw_box_xy(ax, box, color, style="-", width=1.8, label=None, alpha=1.0):
    """Retângulo da caixa vista de cima."""
    corners = box_corners_xy(box)
    closed = np.vstack([corners, corners[:1]])
    ax.plot(closed[:, 0], closed[:, 1], style, color=color, lw=width, label=label, alpha=alpha)


def style_axes(ax, title, xlabel="x (m)", ylabel="y (m)", equal=True):
    ax.set_title(title, fontsize=10, color=INK, loc="left")
    ax.set_xlabel(xlabel, fontsize=8, color=INK_LIGHT)
    ax.set_ylabel(ylabel, fontsize=8, color=INK_LIGHT)
    ax.tick_params(labelsize=7, colors=INK_LIGHT)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(TABLE_GRAY)
    if equal:
        ax.set_aspect("equal", adjustable="datalim")


def save(fig, path):
    fig.savefig(path, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  -> {path}")


def segmentation_with_gt(scene_folder, params, use_color=True):
    """Segmentação com as poses verdadeiras (para isolar a segmentação e o ajuste)."""
    ground_truth = load_ground_truth(scene_folder)
    params.segmentation.use_color = use_color
    segmentation = segment_objects(load_scene(scene_folder), ground_truth.cameras,
                                   len(ground_truth.boxes), params)
    true_boxes = ground_truth_boxes_in_frame(ground_truth, segmentation.T_camera0_table)
    return segmentation, true_boxes, ground_truth


# ---------------------------------------------------------------------------
# Parte 1: registo
# ---------------------------------------------------------------------------

def points_in_table_frame(cloud, T_camera0_table):
    T_table_camera0 = invert_transform(T_camera0_table)
    points = np.asarray(cloud.points)
    return points @ T_table_camera0[:3, :3].T + T_table_camera0[:3, 3]


def vertical_slice(points_table, box):
    """Pontos perto do plano vertical que passa pelo centro da caixa (eixo x da caixa).

    Devolve (coordenada ao longo da caixa, altura, máscara dos pontos escolhidos), em metros.
    """
    c, s = np.cos(box.yaw), np.sin(box.yaw)
    relative = points_table[:, :2] - np.array([box.x, box.y])
    along = relative @ np.array([c, s])          # ao longo do comprimento
    across = relative @ np.array([-s, c])        # ao longo da largura
    keep = ((np.abs(across) < SLICE_HALF_WIDTH)
            & (np.abs(along) < box.length / 2 + SLICE_MARGIN)
            & (points_table[:, 2] > -0.02) & (points_table[:, 2] < box.z + box.height + 0.03))
    return along[keep], points_table[keep, 2], keep


def figure_registration(scenes_dir, params, output_dir):
    scene_folder = Path(scenes_dir) / REGISTRATION_SCENE
    scene = load_scene(scene_folder)
    ground_truth = load_ground_truth(scene_folder)
    print(f"{scene_folder.name}: registo ...", flush=True)
    result = register_scene(scene, params)
    chain = propagate_poses(scene.image_names, scene.camera0_name, result.pairs)

    chain_err = [r["translation_mm"] for r in camera_errors(chain, ground_truth)]
    graph_err = [r["translation_mm"] for r in camera_errors(result.poses, ground_truth)]
    names = [r["image"] for r in camera_errors(result.poses, ground_truth)]

    # Corte da nuvem agregada (resolução original) com as duas versões das poses,
    # no MESMO referencial da mesa (o da segmentação com as poses verdadeiras).
    segmentation, true_boxes, _ = segmentation_with_gt(scene_folder, load_parameters(None))
    box = max(true_boxes, key=lambda b: b.length)
    slices = {}
    for label, poses in (("poses verdadeiras", ground_truth.cameras), ("poses estimadas", result.poses)):
        cloud, camera_ids = aggregate_point_clouds(scene, poses)
        along, height, keep = vertical_slice(points_in_table_frame(cloud, segmentation.T_camera0_table), box)
        slices[label] = (along, height, camera_ids[keep])

    fig = plt.figure(figsize=(12, 3.8))
    grid = fig.add_gridspec(1, 3, width_ratios=[1.1, 1, 1], wspace=0.3)

    ax = fig.add_subplot(grid[0])
    x = np.arange(len(names))
    ax.bar(x - 0.2, chain_err, 0.38, color=ORANGE, label="cadeia (só pares consecutivos)")
    ax.bar(x + 0.2, graph_err, 0.38, color=BLUE, label="grafo de poses (fecho do ciclo)")
    ax.set_xticks(x, names)
    style_axes(ax, f"(a) Erro de posição de cada câmara ({scene_folder.name})",
               xlabel="câmara", ylabel="erro (mm)", equal=False)
    ax.grid(axis="y", color=TABLE_GRAY, lw=0.5)
    ax.set_axisbelow(True)
    ax.set_ylim(0, 1.35 * max(chain_err + graph_err))   # espaço para a legenda
    ax.legend(fontsize=7, frameon=False, loc="upper left")

    half = box.length / 2 * 1000
    top = (box.z + box.height) * 1000
    for k, (label, (along, height, cameras)) in enumerate(slices.items()):
        along, height = along * 1000, height * 1000
        ax = fig.add_subplot(grid[k + 1])
        # Cor = câmara que viu o ponto (as 3 câmaras com mais pontos no zoom; as outras a cinzento).
        in_zoom = (along < -half + CORNER_ZOOM_MM[0]) & (height > top - CORNER_ZOOM_MM[1])
        ids, counts = np.unique(cameras[in_zoom], return_counts=True)
        main_cameras = ids[np.argsort(counts)[::-1][:len(SERIES)]]
        others = ~np.isin(cameras, main_cameras)
        ax.scatter(along[others], height[others], s=1.5, color=POINTS_GRAY, linewidths=0, label="outras câmaras")
        for color, camera in zip(SERIES, sorted(main_cameras)):
            mine = cameras == camera
            ax.scatter(along[mine], height[mine], s=2, color=color, linewidths=0,
                       label=f"câmara {scene.image_names[camera]}")
        ax.plot([-half, -half, -half + CORNER_ZOOM_MM[0]], [top - CORNER_ZOOM_MM[1], top, top], "--",
                color=ORANGE, lw=1.2, label="caixa verdadeira")
        # Espessura das superfícies: desvio padrão da altura dos pontos do topo
        # e da posição dos pontos da face lateral (longe do canto, para não misturar).
        top_points = (along > -half + 20) & (along < half - 20) & (np.abs(height - top) < 15)
        side_points = (np.abs(along + half) < 15) & (height > 20) & (height < top - 20)
        ax.text(0.97, 0.05, f"espessura (desvio padrão)\ntopo: {np.std(height[top_points]):.1f} mm\n"
                f"face lateral: {np.std(along[side_points]):.1f} mm",
                transform=ax.transAxes, ha="right", va="bottom", fontsize=7, color=INK)
        style_axes(ax, f"({'bc'[k]}) Canto de uma caixa, {label}",
                   xlabel="ao longo da caixa (mm)", ylabel="altura acima da mesa (mm)", equal=False)
        ax.set_xlim(-half - 15, -half + CORNER_ZOOM_MM[0])
        ax.set_ylim(top - CORNER_ZOOM_MM[1], top + 12)
        ax.set_aspect("equal", adjustable="box")
        ax.legend(fontsize=7, frameon=False, loc="center right", markerscale=4)
    save(fig, Path(output_dir) / "registo.png")


# ---------------------------------------------------------------------------
# Parte 2: segmentação
# ---------------------------------------------------------------------------

def draw_segmentation(ax, segmentation, title):
    points = points_in_table_frame(segmentation.cloud, segmentation.T_camera0_table)
    on_table = np.abs(points[:, 2]) < 0.01
    table = points[on_table]
    idx = subsample(table, 15000)
    ax.scatter(table[idx, 0], table[idx, 1], s=0.5, color=TABLE_GRAY, linewidths=0)
    for k, cluster in enumerate(segmentation.clusters):
        idx = subsample(cluster)
        ax.scatter(cluster[idx, 0], cluster[idx, 1], s=1.0, linewidths=0,
                   color=SERIES[k % len(SERIES)], label=f"grupo {k + 1} ({len(cluster)} pontos)")
    style_axes(ax, title)
    ax.legend(fontsize=7, frameon=False, markerscale=8, loc="upper right")


def figure_segmentation(scenes_dir, params_file, output_dir):
    scene_folder = Path(scenes_dir) / SEGMENTATION_SCENE
    print(f"{scene_folder.name}: segmentação ...", flush=True)
    without_color, _, _ = segmentation_with_gt(scene_folder, load_parameters(params_file), use_color=False)
    with_color, _, _ = segmentation_with_gt(scene_folder, load_parameters(params_file), use_color=True)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    draw_segmentation(axes[0], without_color,
                      f"(a) {scene_folder.name}: só clustering euclidiano")
    draw_segmentation(axes[1], with_color,
                      f"(b) {scene_folder.name}: + divisão pela cromaticidade")
    fig.suptitle("Segmentação no referencial da mesa (tampo a cinzento), poses verdadeiras",
                 fontsize=10, color=INK_LIGHT, y=0.99)
    save(fig, Path(output_dir) / "segmentacao.png")


# ---------------------------------------------------------------------------
# Parte 3: ajuste
# ---------------------------------------------------------------------------

def figure_fitting(scenes_dir, params_file, output_dir):
    fig, axes = plt.subplots(2, 3, figsize=(12, 7.6))
    for ax, name in zip(axes.flat, FITTING_SCENES):
        scene_folder = Path(scenes_dir) / name
        if not scene_folder.is_dir():
            ax.set_visible(False)
            continue
        print(f"{name}: ajuste ...", flush=True)
        params = load_parameters(params_file)
        segmentation, true_boxes, _ = segmentation_with_gt(scene_folder, params)
        bbox = bounding_boxes(segmentation, len(true_boxes), params)
        fit = fit_segmentation(segmentation, len(true_boxes), params)

        points = np.vstack(segmentation.clusters)
        idx = subsample(points)
        ax.scatter(points[idx, 0], points[idx, 1], s=0.5, color=POINTS_GRAY, linewidths=0)
        for k, box in enumerate(true_boxes):
            draw_box_xy(ax, box, INK, "--", 1.2, "verdadeira" if k == 0 else None)
        for k, box in enumerate(bbox):
            draw_box_xy(ax, box, ORANGE, "-", 1.6, "bounding box" if k == 0 else None)
        for k, box in enumerate(fit.boxes):
            draw_box_xy(ax, box, BLUE, "-", 1.8, "otimização" if k == 0 else None)
        style_axes(ax, name)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=9, frameon=False)
    fig.suptitle("Vista de cima no referencial da mesa (poses verdadeiras)",
                 fontsize=10, color=INK_LIGHT, y=0.995)
    fig.tight_layout(rect=(0, 0.04, 1, 0.98))
    save(fig, Path(output_dir) / "ajuste.png")


def figure_evolution(scenes_dir, params_file, output_dir):
    scene_folder = Path(scenes_dir) / EVOLUTION_SCENE
    print(f"{scene_folder.name}: evolução do ajuste ...", flush=True)
    params = load_parameters(params_file)
    params.fitting.record_history = True
    segmentation, true_boxes, _ = segmentation_with_gt(scene_folder, params)
    fit = fit_segmentation(segmentation, len(true_boxes), params)
    history = fit.history
    points = np.vstack(segmentation.clusters)

    # Distância mediana dos pontos ao modelo em cada estado guardado (só melhorias).
    medians = [float(np.median(point_residuals(points, boxes)[0])) * 1000 for boxes in history]

    last = len(history) - 1
    shown = sorted({0, last // 4, last // 2, last})
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), gridspec_kw={"width_ratios": [1.2, 1]})
    ax = axes[0]
    idx = subsample(points)
    ax.scatter(points[idx, 0], points[idx, 1], s=0.5, color=POINTS_GRAY, linewidths=0)
    for color, step in zip(BLUE_RAMP[-len(shown):], shown):
        label = "estimativa inicial" if step == 0 else f"estado {step} de {last}"
        for k, box in enumerate(history[step]):
            draw_box_xy(ax, box, color, "-", 1.8, label if k == 0 else None)
    # As verdadeiras por cima, a tracejado: no fim coincidem com a solução final.
    for k, box in enumerate(true_boxes):
        draw_box_xy(ax, box, ORANGE, "--", 1.4, "verdadeira" if k == 0 else None)
    style_axes(ax, f"(a) {scene_folder.name}: caixas ao longo da otimização")
    ax.legend(fontsize=7, frameon=False, loc="upper right")

    ax = axes[1]
    ax.plot(range(len(medians)), medians, color=BLUE, lw=2)
    ax.scatter(shown, [medians[s] for s in shown], color=[BLUE_RAMP[-len(shown):][k] for k in range(len(shown))],
               s=40, zorder=3, edgecolors="white", linewidths=2)
    ax.set_yscale("log")
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    plain = matplotlib.ticker.FuncFormatter(lambda value, _: f"{value:g}")
    ax.yaxis.set_major_formatter(plain)
    ax.yaxis.set_minor_formatter(plain)
    ax.grid(color=TABLE_GRAY, lw=0.5, which="both")
    ax.set_axisbelow(True)
    style_axes(ax, "(b) Distância mediana dos pontos ao modelo",
               xlabel="estado guardado (cada vez que o custo desce)", ylabel="mm (escala log)", equal=False)
    save(fig, Path(output_dir) / "evolucao_ajuste.png")


# ---------------------------------------------------------------------------
# Sistema completo: IoU por cena
# ---------------------------------------------------------------------------

def figure_iou(summary_path, output_dir):
    rows = {r["scene"]: r for r in json.loads(Path(summary_path).read_text())}
    bases = sorted({s.replace("_no_noise", "") for s in rows})
    noisy = [rows.get(b, {}).get("mean_iou") or 0.0 for b in bases]
    clean = [rows.get(f"{b}_no_noise", {}).get("mean_iou") or 0.0 for b in bases]

    fig, ax = plt.subplots(figsize=(8, 4.8))
    y = np.arange(len(bases))[::-1]
    ax.barh(y + 0.2, clean, 0.38, color=ORANGE, label="sem ruído")
    ax.barh(y - 0.2, noisy, 0.38, color=BLUE, label="com ruído")
    mean_noisy = float(np.mean([v for v in noisy if v > 0]))
    ax.axvline(mean_noisy, color=INK_LIGHT, lw=1, ls="--")
    ax.text(mean_noisy, len(bases) - 0.4, f" média com ruído: {mean_noisy:.2f}",
            fontsize=7, color=INK_LIGHT, va="bottom")
    ax.set_yticks(y, bases)
    ax.set_xlim(0, 1)
    ax.grid(axis="x", color=TABLE_GRAY, lw=0.5)
    ax.set_axisbelow(True)
    style_axes(ax, "IoU 3D médio por cena, sistema completo (poses estimadas)",
               xlabel="IoU 3D", ylabel="", equal=False)
    ax.legend(fontsize=8, frameon=False, loc="lower left", bbox_to_anchor=(0, 1.04), ncol=2)
    save(fig, Path(output_dir) / "iou_por_cena.png")


def main(argv=None):
    args = parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="[%(levelname)s] %(message)s")
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    steps = {
        "registo": lambda: figure_registration(args.scenes_dir, load_parameters(args.params), args.output_dir),
        "segmentacao": lambda: figure_segmentation(args.scenes_dir, args.params, args.output_dir),
        "ajuste": lambda: figure_fitting(args.scenes_dir, args.params, args.output_dir),
        "evolucao": lambda: figure_evolution(args.scenes_dir, args.params, args.output_dir),
        "iou": lambda: figure_iou(args.summary, args.output_dir),
    }
    for name in args.only:
        try:
            steps[name]()
        except Exception as error:  # noqa: BLE001 - uma figura falhada não impede as outras
            print(f"  figura '{name}' falhou: {type(error).__name__}: {error}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
