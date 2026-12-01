#!/usr/bin/env python3
"""
Casos impossíveis do Nível 3: para onde vai a junta entre duas caixas durante o ajuste?

    ./analysis/seam_scan.py --scenes_dir <pasta> [--only level_3_aligned level_3_widths level_3_heights]

Para cada cena (um grupo com duas caixas da mesma cor), a estimativa inicial é
um corte vertical perpendicular ao lado maior do grupo, em várias posições
(quantis da projeção dos pontos). A partir de cada uma corre-se o ajuste
completo e mede-se onde ficou a junta no fim.

  - Se a junta final vai para a posição verdadeira, venha de onde vier, os
    dados chegam para separar as caixas.
  - Se a junta final fica onde começou (sobre a diagonal) com o mesmo custo,
    qualquer posição explica os pontos igualmente bem: é um caso impossível de
    resolver, por falta de informação.

Usa as poses verdadeiras (para não misturar erros de registo) e escreve
results/seam_scan.png e results/seam_scan.md.
"""

import argparse
import sys
from pathlib import Path

REPO_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_DIR))

import numpy as np  # noqa: E402

from evaluation.ground_truth import ground_truth_boxes_in_frame, load_ground_truth  # noqa: E402
from evaluation.report import markdown_table  # noqa: E402
from saviboxes.fitting import (boxes_from_labels, optimize_boxes, robust_rectangle,  # noqa: E402
                               voxel_downsample)
from saviboxes.parameters import Parameters  # noqa: E402
from saviboxes.scene_io import load_scene  # noqa: E402
from saviboxes.segmentation import segment_objects  # noqa: E402
from saviboxes.visualization import box_corners_3d  # noqa: E402

DEFAULT_SCENES = ["level_3_aligned", "level_3_widths", "level_3_heights"]
SEAM_FRACTIONS = np.linspace(0.1, 0.9, 17)
CM = 100.0
MINIMUM_TOLERANCE = 0.05          # custo até 5% acima do mínimo conta como "chegou ao mínimo"

# Paleta (skill dataviz: categóricas por ordem fixa, texto em tinta neutra)
SERIES_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600"]
TEXT_PRIMARY, TEXT_SECONDARY, GRID = "#191919", "#666666", "#e6e6e6"


def scan_scene(scene_folder, params):
    ground_truth = load_ground_truth(scene_folder)
    segmentation = segment_objects(load_scene(scene_folder), ground_truth.cameras, 2, params)
    if len(segmentation.clusters) != 1:
        raise RuntimeError(f"esperava 1 grupo, há {len(segmentation.clusters)}")
    points = voxel_downsample(segmentation.clusters[0], params.fitting.voxel_size)

    # Eixo ao longo do lado maior do grupo (a junta é perpendicular a ele).
    _, _, yaw, length, width = robust_rectangle(points[:, :2])
    if width > length:
        yaw += np.pi / 2
    axis = np.array([np.cos(yaw), np.sin(yaw)])
    projection = points[:, :2] @ axis

    start = np.percentile(projection, 1)          # ponta do grupo (robusta a pontos soltos)

    def seam_position_cm(boxes):
        """Posição da junta (cm desde a ponta do grupo): fim da caixa com menor projeção."""
        first = min(boxes, key=lambda b: np.dot([b.x, b.y], axis))
        return float(((box_corners_3d(first)[:, :2] @ axis).max() - start) * CM)

    costs, initials, finals = [], [], []
    for fraction in SEAM_FRACTIONS:
        cut = np.quantile(projection, fraction)
        labels = (projection > cut).astype(int)
        boxes, cost, _ = optimize_boxes(points, boxes_from_labels(points, labels, 2, params.fitting),
                                        params.fitting)
        costs.append(cost)
        initials.append((cut - start) * CM)
        finals.append(seam_position_cm(boxes))

    true_boxes = ground_truth_boxes_in_frame(ground_truth, segmentation.T_camera0_table)
    return np.array(costs), np.array(initials), np.array(finals), seam_position_cm(true_boxes)


def plot(results, output):
    """Junta final vs junta inicial. Marcadores vazios: o ajuste não chegou ao custo mínimo."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 5.2), dpi=150)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color(GRID)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=TEXT_SECONDARY)
    top = max(max(i.max(), f.max(), t) for _, i, f, t in results.values()) * 1.05
    ax.plot([0, top], [0, top], color=TEXT_SECONDARY, linewidth=1, linestyle=":")
    ax.annotate("a junta não se move", (top * 0.97, top * 0.97), xytext=(-4, 6), textcoords="offset points",
                ha="right", color=TEXT_SECONDARY, fontsize=8)
    for (name, (costs, initials, finals, true_cm)), color in zip(results.items(), SERIES_COLORS):
        at_minimum = costs <= costs.min() * (1 + MINIMUM_TOLERANCE)
        ax.plot(initials, finals, color=color, linewidth=2, label=name, zorder=2)
        ax.scatter(initials[at_minimum], finals[at_minimum], s=36, color=color,
                   edgecolors="white", linewidths=1.5, zorder=3)
        ax.scatter(initials[~at_minimum], finals[~at_minimum], s=36, facecolors="white",
                   edgecolors=color, linewidths=1.5, zorder=3)
        ax.axhline(true_cm, color=color, linewidth=1, linestyle="--", zorder=1)
    ax.set_xlim(0, top)
    ax.set_ylim(0, top)
    ax.set_xlabel("Junta na estimativa inicial (cm desde a ponta do grupo)", color=TEXT_PRIMARY)
    ax.set_ylabel("Junta no fim do ajuste (cm)", color=TEXT_PRIMARY)
    ax.set_title("Para onde vai a junta entre as duas caixas?", color=TEXT_PRIMARY, fontsize=11, loc="left", pad=18)
    ax.text(0, 1.015, "tracejado da mesma cor: junta verdadeira · marcador vazio: não chegou ao custo mínimo",
            transform=ax.transAxes, color=TEXT_SECONDARY, fontsize=8, va="bottom")
    ax.legend(frameon=False, labelcolor=TEXT_PRIMARY, loc="lower right")
    fig.tight_layout()
    fig.savefig(output)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Custo vs posição da junta (casos impossíveis)")
    parser.add_argument("--scenes_dir", required=True)
    parser.add_argument("--only", nargs="*", default=DEFAULT_SCENES)
    parser.add_argument("--results_dir", default=str(REPO_DIR / "results"))
    args = parser.parse_args(argv)

    params = Parameters()
    results, rows = {}, []
    for name in args.only:
        print(f"{name} ...", flush=True)
        try:
            costs, initials, finals, true_cm = scan_scene(Path(args.scenes_dir) / name, params)
        except Exception as error:  # noqa: BLE001
            print(f"  falhou: {type(error).__name__}: {error}")
            continue
        results[name] = (costs, initials, finals, true_cm)
        at_minimum = costs <= costs.min() * (1 + MINIMUM_TOLERANCE)
        rows.append({"scene": name, "true": true_cm,
                     "final_min": float(finals[at_minimum].min()), "final_max": float(finals[at_minimum].max()),
                     "starts": f"{at_minimum.sum()}/{len(costs)}"})

    out = Path(args.results_dir)
    out.mkdir(parents=True, exist_ok=True)
    plot(results, out / "seam_scan.png")
    table = markdown_table(rows, [("scene", "Cena"), ("true", "Junta verdadeira (cm)"),
                                  ("final_min", "Junta final: mín. (cm)"), ("final_max", "Junta final: máx. (cm)"),
                                  ("starts", "Arranques que chegam ao custo mínimo")], decimals=2)
    print("\n" + table)
    (out / "seam_scan.md").write_text(table + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
