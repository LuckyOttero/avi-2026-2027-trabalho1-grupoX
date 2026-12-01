#!/usr/bin/env python3
"""
Nível 4: as três maneiras de usar a cor, e a sua robustez a pontos com a cor errada.

    ./analysis/color_study.py --scenes_dir <pasta> [--only level_4 level_4_mixed] [--fractions 0 0.05 0.1 0.2]

  (a) separar os pontos pela cor (segmentação) e aplicar a bounding box a cada conjunto;
  (b) separar os pontos pela cor e ajustar as caixas (otimização só geométrica);
  (c) sem separar pela cor: a cor entra na função objetivo. Cada ponto escolhe a
      caixa que melhor explica a sua posição E a sua cor (fitting.use_color).

Para medir a robustez, uma fração dos pontos à volta da mesa recebe a cor de
outro ponto qualquer dessa zona (de outra caixa ou da mesa), como acontece nas
fronteiras entre objetos, com reflexos ou com a cor desalinhada da profundidade.
Usa as poses verdadeiras (para não misturar erros de registo).

Escreve a tabela no ecrã e em results/color_study.md.
"""

import argparse
import copy
import logging
import sys
from pathlib import Path

REPO_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_DIR))

import numpy as np  # noqa: E402

from evaluation.ground_truth import load_ground_truth  # noqa: E402
from evaluation.metrics import evaluate_scene  # noqa: E402
from evaluation.report import markdown_table  # noqa: E402
from saviboxes.baseline_bbox import bounding_boxes  # noqa: E402
from saviboxes.fitting import fit_segmentation, table_boxes_to_estimates  # noqa: E402
from saviboxes.parameters import Parameters  # noqa: E402
from saviboxes.registration import aggregate_point_clouds  # noqa: E402
from saviboxes.result_io import SceneResult, complete_boxes, result_to_dict  # noqa: E402
from saviboxes.scene_io import load_scene  # noqa: E402
from saviboxes.segmentation import look_at_point, segment_point_cloud  # noqa: E402

DEFAULT_SCENES = ["level_4", "level_4_mixed", "level_4_no_noise", "level_4_mixed_no_noise"]
DEFAULT_FRACTIONS = [0.0, 0.05, 0.1, 0.2]
CORRUPTION_RADIUS = 0.6     # m à volta do ponto para onde as câmaras olham (a mesa e as caixas)
SEED = 0


def corrupt_colors(cloud, camera_poses, fraction, rng):
    """Cópia da nuvem em que `fraction` dos pontos perto da mesa tem a cor de outro ponto dessa zona."""
    cloud = copy.deepcopy(cloud)
    points, colors = np.asarray(cloud.points), np.asarray(cloud.colors).copy()
    near = np.flatnonzero(np.linalg.norm(points - look_at_point(camera_poses, 1.2), axis=1) < CORRUPTION_RADIUS)
    chosen = rng.choice(near, int(fraction * len(near)), replace=False)
    colors[chosen] = colors[rng.choice(near, len(chosen))]
    cloud.colors = __import__("open3d").utility.Vector3dVector(colors)
    return cloud


def iou_of(boxes, segmentation, cameras, ground_truth, params):
    n = len(ground_truth.boxes)
    estimates = complete_boxes(table_boxes_to_estimates(boxes, segmentation.T_camera0_table, "x"), n,
                               params.fallback)
    return evaluate_scene(result_to_dict(SceneResult(cameras=cameras, boxes=estimates)),
                          ground_truth)["summary"]["mean_iou"]


def run_approaches(cloud, cameras, ground_truth):
    n = len(ground_truth.boxes)
    with_color = Parameters()                                   # segmentação com cor
    seg = segment_point_cloud(cloud, cameras, n, with_color)
    iou_a = iou_of(bounding_boxes(seg, n, with_color), seg, cameras, ground_truth, with_color)
    iou_b = iou_of(fit_segmentation(seg, n, with_color).boxes, seg, cameras, ground_truth, with_color)

    color_in_objective = Parameters()                           # segmentação só geométrica
    color_in_objective.segmentation.use_color = False
    color_in_objective.fitting.use_color = True
    seg_c = segment_point_cloud(cloud, cameras, n, color_in_objective)
    iou_c = iou_of(fit_segmentation(seg_c, n, color_in_objective).boxes, seg_c, cameras, ground_truth,
                   color_in_objective)
    return iou_a, iou_b, iou_c, len(seg.clusters), len(seg_c.clusters)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Nível 4: (a) cor+bbox, (b) cor+ajuste, (c) cor na função objetivo")
    parser.add_argument("--scenes_dir", required=True)
    parser.add_argument("--only", nargs="*", default=DEFAULT_SCENES)
    parser.add_argument("--fractions", nargs="*", type=float, default=DEFAULT_FRACTIONS)
    parser.add_argument("--results_dir", default=str(REPO_DIR / "results"))
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.WARNING)

    rows = []
    for name in args.only:
        folder = Path(args.scenes_dir) / name
        if not folder.is_dir():
            print(f"{name}: não existe, ignorada")
            continue
        ground_truth = load_ground_truth(folder)
        cloud, _ = aggregate_point_clouds(load_scene(folder), ground_truth.cameras)
        for fraction in args.fractions:
            print(f"{name}, {fraction:.0%} de cores erradas ...", flush=True)
            rng = np.random.default_rng(SEED)
            corrupted = corrupt_colors(cloud, ground_truth.cameras, fraction, rng)
            a, b, c, groups_color, groups_geom = run_approaches(corrupted, ground_truth.cameras, ground_truth)
            rows.append({"scene": name, "fraction": f"{fraction:.0%}", "a": a, "b": b, "c": c,
                         "groups": f"{groups_color} / {groups_geom}"})

    summary = []
    for fraction in args.fractions:
        label = f"{fraction:.0%}"
        selected = [r for r in rows if r["fraction"] == label]
        if selected:
            summary.append({"fraction": label, **{k: float(np.mean([r[k] for r in selected])) for k in "abc"}})

    columns = [("a", "(a) cor + bbox"), ("b", "(b) cor + ajuste"), ("c", "(c) cor na função objetivo")]
    text = ("## Nível 4: IoU 3D médio com pontos de cor errada (poses verdadeiras)\n\n"
            + markdown_table(summary, [("fraction", "Cores erradas")] + columns, decimals=3)
            + "\n\n### Por cena\n\n"
            + markdown_table(rows, [("scene", "Cena"), ("fraction", "Cores erradas")] + columns
                             + [("groups", "Grupos: com cor / só geometria")], decimals=3))
    print("\n" + text)
    out = Path(args.results_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "color_study.md").write_text(text + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
