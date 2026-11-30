#!/usr/bin/env python3
"""
Estudo da segmentação (Parte 2), nas cenas com ground truth.

    ./analysis/segmentation_study.py --scenes_dir <pasta> [--only cena ...]
                                     [--poses gt|result] [--show]

--poses gt      (por omissão) junta as nuvens com as poses VERDADEIRAS, como pede o
                enunciado, para avaliar só a segmentação, sem erros de registo;
--poses result  usa as poses estimadas em results/<cena>/result.json (o sistema completo).
--show          abre a visualização da segmentação de cada cena.

Escreve a tabela no ecrã e em results/segmentation_study_<poses>.md.
"""

import argparse
import logging
import sys
import time
from pathlib import Path

REPO_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_DIR))

import numpy as np  # noqa: E402

from evaluation.ground_truth import has_ground_truth, load_ground_truth  # noqa: E402
from evaluation.report import markdown_table  # noqa: E402
from evaluation.segmentation_metrics import segmentation_metrics  # noqa: E402
from saviboxes.parameters import load_parameters  # noqa: E402
from saviboxes.result_io import load_result  # noqa: E402
from saviboxes.scene_io import load_scene  # noqa: E402
from saviboxes.segmentation import segment_objects  # noqa: E402


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Estudo da segmentação (precisão / recall)")
    parser.add_argument("--scenes_dir", required=True)
    parser.add_argument("--only", nargs="*", default=None)
    parser.add_argument("--poses", choices=["gt", "result"], default="gt")
    parser.add_argument("--results_dir", default=str(REPO_DIR / "results"))
    parser.add_argument("--params", default=None)
    parser.add_argument("--show", action="store_true")
    return parser.parse_args(argv)


def camera_poses(scene_folder, ground_truth, args):
    if args.poses == "gt":
        return ground_truth.cameras
    result = load_result(Path(args.results_dir) / scene_folder.name / "result.json")
    return {c["image"]: np.array(c["T_camera0_camera"]) for c in result["cameras"]}


COLUMNS = [("scene", "Cena"), ("found", "Conjuntos / caixas"), ("color_split", "Cor usada"),
           ("mean_precision", "Precisão média"), ("mean_recall", "Recall médio"),
           ("per_box", "Precisão / recall por caixa"), ("seconds", "Tempo (s)")]


def main(argv=None):
    args = parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="[%(levelname)s] %(message)s")
    scenes = [p for p in sorted(Path(args.scenes_dir).iterdir())
              if p.is_dir() and has_ground_truth(p) and (not args.only or p.name in args.only)]
    rows = []
    for scene_folder in scenes:
        print(f"{scene_folder.name} ...", flush=True)
        try:
            ground_truth = load_ground_truth(scene_folder)
            start = time.perf_counter()
            segmentation = segment_objects(load_scene(scene_folder), camera_poses(scene_folder, ground_truth, args),
                                           len(ground_truth.boxes), load_parameters(args.params))
            seconds = time.perf_counter() - start
            metrics = segmentation_metrics(segmentation, ground_truth)
            summary = metrics["summary"]
            rows.append({
                "scene": scene_folder.name,
                "found": f"{summary['num_segments']} / {summary['num_gt_boxes']}",
                "color_split": "sim" if summary["color_split"] else "não",
                "mean_precision": summary["mean_precision"],
                "mean_recall": summary["mean_recall"],
                "per_box": ", ".join(f"{r['precision']:.2f}/{r['recall']:.2f}" for r in metrics["boxes"]),
                "seconds": seconds,
            })
            if args.show:
                from saviboxes.visualization import show_segmentation
                show_segmentation(segmentation, title=f"Segmentação: {scene_folder.name}")
        except Exception as error:  # noqa: BLE001
            print(f"  falhou: {type(error).__name__}: {error}")
            rows.append({"scene": scene_folder.name, "found": "erro"})

    poses_label = "poses verdadeiras" if args.poses == "gt" else "poses estimadas"
    table = f"## Estudo da segmentação ({poses_label})\n\n" + markdown_table(rows, COLUMNS, decimals=3)
    print("\n" + table)
    output = Path(args.results_dir) / f"segmentation_study_{args.poses}.md"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(table + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
