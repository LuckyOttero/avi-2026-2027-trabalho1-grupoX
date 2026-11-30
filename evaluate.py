#!/usr/bin/env python3
"""
Avalia um result.json contra o ground_truth.json da cena.

    ./evaluate.py --scene <pasta_da_cena> [--result <result.json>] [--save <evaluation.json>]

Está separado do main.py de propósito: o pipeline de estimação nunca vê o
ground truth.
"""

import argparse
import json
import sys
from pathlib import Path

from evaluation.ground_truth import load_ground_truth
from evaluation.metrics import evaluate_scene
from evaluation.report import format_scene_report
from saviboxes.result_io import load_result, validate_result_dict


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Avaliação SAVIBoxes contra o ground truth")
    parser.add_argument("--scene", required=True, help="pasta da cena (com ground_truth.json)")
    parser.add_argument("--result", default=None, help="result.json (por omissão: <scene>/result.json)")
    parser.add_argument("--save", default=None, help="guarda a avaliação completa neste JSON")
    parser.add_argument("--show_registration", action="store_true",
                        help="mostra a nuvem agregada estimada sobreposta à verdadeira, "
                             "e a nuvem agregada com uma cor por câmara")
    return parser.parse_args(argv)


def evaluate_files(scene_folder, result_path):
    """Lê os dois ficheiros e devolve a avaliação (dict)."""
    result = load_result(result_path)
    problems = validate_result_dict(result)
    if problems:
        print("AVISO: result.json com problemas de formato:", *problems, sep="\n  ", file=sys.stderr)
    return evaluate_scene(result, load_ground_truth(scene_folder))


def main(argv=None):
    args = parse_args(argv)
    scene = Path(args.scene)
    result_path = Path(args.result) if args.result else scene / "result.json"

    evaluation = evaluate_files(scene, result_path)
    print(format_scene_report(scene.name, evaluation))

    if args.save:
        with open(args.save, "w") as f:
            json.dump(evaluation, f, indent=2)

    if args.show_registration:
        show_registration(scene, result_path)
    return 0


def show_registration(scene_folder, result_path):
    """Janelas do Open3D: (1) estimado vs verdadeiro; (2) cor por câmara; (3) cor real."""
    import numpy as np
    from saviboxes.scene_io import load_scene
    from saviboxes.visualization import show_aggregated_cloud, show_registration_vs_ground_truth

    scene = load_scene(scene_folder)
    estimated = {c["image"]: np.array(c["T_camera0_camera"]) for c in load_result(result_path)["cameras"]}
    true = load_ground_truth(scene_folder).cameras
    show_registration_vs_ground_truth(scene, estimated, true)
    show_aggregated_cloud(scene, estimated, color_by="camera", title="Nuvem agregada: cor por câmara")
    show_aggregated_cloud(scene, estimated, color_by="rgb", title="Nuvem agregada: cor real")


if __name__ == "__main__":
    sys.exit(main())
