#!/usr/bin/env python3
"""
Estudo da Parte 3: bounding box (método base) vs ajuste por otimização.

    ./analysis/fitting_study.py --scenes_dir <pasta> [--only cena ...] [--poses gt|result] [--show]

Para cada cena com ground truth: segmentação -> as duas estimativas -> erros
de cada caixa (evaluation/metrics.py). Escreve duas tabelas, por cena e por
nível (média das cenas desse nível), no ecrã e em results/fitting_study_<poses>.md.

--poses gt      (por omissão) poses verdadeiras: mede só a segmentação + o ajuste;
--poses result  poses de results/<cena>/result.json: o sistema completo.
--show          por cena: animação da otimização e caixas finais vs verdadeiras.
"""

import argparse
import logging
import re
import sys
import time
from pathlib import Path

REPO_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_DIR))

import numpy as np  # noqa: E402

from evaluation.ground_truth import (ground_truth_boxes_in_frame, has_ground_truth,  # noqa: E402
                                     load_ground_truth)
from evaluation.metrics import evaluate_scene  # noqa: E402
from evaluation.report import markdown_table  # noqa: E402
from saviboxes.baseline_bbox import bounding_boxes  # noqa: E402
from saviboxes.fitting import fit_segmentation, table_boxes_to_estimates  # noqa: E402
from saviboxes.parameters import load_parameters  # noqa: E402
from saviboxes.result_io import SceneResult, complete_boxes, load_result, result_to_dict  # noqa: E402
from saviboxes.scene_io import load_scene  # noqa: E402
from saviboxes.segmentation import segment_objects  # noqa: E402

ERROR_KEYS = ("position_mm", "z_mm", "yaw_deg", "length_mm", "width_mm", "height_mm")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Bounding box vs ajuste por otimização")
    parser.add_argument("--scenes_dir", required=True)
    parser.add_argument("--only", nargs="*", default=None)
    parser.add_argument("--poses", choices=["gt", "result"], default="gt")
    parser.add_argument("--results_dir", default=str(REPO_DIR / "results"))
    parser.add_argument("--params", default=None)
    parser.add_argument("--show", action="store_true")
    return parser.parse_args(argv)


def level_of(scene_name):
    match = re.search(r"level_(\d)", scene_name)
    return f"Nível {match.group(1)}" if match else "Outras"


def evaluate_boxes(boxes, segmentation, cameras, ground_truth, num_boxes, params, source):
    estimates = complete_boxes(table_boxes_to_estimates(boxes, segmentation.T_camera0_table, source),
                               num_boxes, params.fallback)
    return evaluate_scene(result_to_dict(SceneResult(cameras=cameras, boxes=estimates)), ground_truth)


def summary_row(scene, method, evaluation, seconds):
    rows = evaluation["boxes"]
    row = {"scene": scene, "level": level_of(scene), "method": method,
           "iou": evaluation["summary"]["mean_iou"], "seconds": seconds}
    for key in ERROR_KEYS:
        values = [abs(r[key]) for r in rows if r.get(key) is not None]
        row[key] = float(np.mean(values)) if values else None
    return row


def study_scene(scene_folder, args):
    params = load_parameters(args.params)
    params.fitting.record_history = args.show
    ground_truth = load_ground_truth(scene_folder)
    num_boxes = len(ground_truth.boxes)
    if args.poses == "gt":
        cameras = ground_truth.cameras
    else:
        result = load_result(Path(args.results_dir) / scene_folder.name / "result.json")
        cameras = {c["image"]: np.array(c["T_camera0_camera"]) for c in result["cameras"]}

    segmentation = segment_objects(load_scene(scene_folder), cameras, num_boxes, params)

    start = time.perf_counter()
    bbox = bounding_boxes(segmentation, num_boxes, params)
    bbox_seconds = time.perf_counter() - start
    fit = fit_segmentation(segmentation, num_boxes, params)

    rows = [summary_row(scene_folder.name, "bounding box",
                        evaluate_boxes(bbox, segmentation, cameras, ground_truth, num_boxes, params, "bbox"),
                        bbox_seconds),
            summary_row(scene_folder.name, "otimização",
                        evaluate_boxes(fit.boxes, segmentation, cameras, ground_truth, num_boxes, params,
                                       "optimization"),
                        fit.seconds)]

    if args.show:
        from saviboxes.visualization import animate_fitting, show_boxes
        points = np.vstack(segmentation.clusters)
        colors = np.vstack(segmentation.cluster_colors)
        true_boxes = ground_truth_boxes_in_frame(ground_truth, segmentation.T_camera0_table)
        animate_fitting(points, fit.history, true_boxes, colors=colors,
                        title=f"{scene_folder.name}: evolução do ajuste")
        show_boxes(points, bbox, true_boxes, colors=colors,
                   title=f"{scene_folder.name}: bounding box (laranja) vs verdadeiras (azul)")
        show_boxes(points, fit.boxes, true_boxes, colors=colors,
                   title=f"{scene_folder.name}: otimização (laranja) vs verdadeiras (azul)")
    return rows


def per_level(rows):
    """Média, por nível e por método, das linhas das cenas."""
    out = []
    for level in sorted({r["level"] for r in rows}):
        for method in ("bounding box", "otimização"):
            selected = [r for r in rows if r["level"] == level and r["method"] == method and r.get("iou") is not None]
            if not selected:
                continue
            row = {"level": level, "method": method, "scenes": len(selected)}
            for key in ("iou",) + ERROR_KEYS:
                values = [r[key] for r in selected if r.get(key) is not None]
                row[key] = float(np.mean(values)) if values else None
            out.append(row)
    return out


ERROR_COLUMNS = [("iou", "IoU 3D"), ("position_mm", "Posição (mm)"), ("z_mm", "z (mm)"),
                 ("yaw_deg", "Yaw (°)"), ("length_mm", "Length (mm)"), ("width_mm", "Width (mm)"),
                 ("height_mm", "Height (mm)")]


def main(argv=None):
    args = parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="[%(levelname)s] %(message)s")
    scenes = [p for p in sorted(Path(args.scenes_dir).iterdir())
              if p.is_dir() and has_ground_truth(p) and (not args.only or p.name in args.only)]
    rows = []
    for scene_folder in scenes:
        print(f"{scene_folder.name} ...", flush=True)
        try:
            rows += study_scene(scene_folder, args)
        except Exception as error:  # noqa: BLE001
            print(f"  falhou: {type(error).__name__}: {error}")

    poses_label = "poses verdadeiras" if args.poses == "gt" else "poses estimadas"
    text = (f"## Ajuste das caixas: erros médios por nível ({poses_label})\n\n"
            + markdown_table(per_level(rows), [("level", "Nível"), ("method", "Método"), ("scenes", "Cenas")]
                             + ERROR_COLUMNS, decimals=2)
            + f"\n\n## Ajuste das caixas: por cena ({poses_label})\n\n"
            + markdown_table(rows, [("scene", "Cena"), ("method", "Método")] + ERROR_COLUMNS
                             + [("seconds", "Tempo (s)")], decimals=2))
    print("\n" + text)
    output = Path(args.results_dir) / f"fitting_study_{args.poses}.md"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(text + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
