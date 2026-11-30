#!/usr/bin/env python3
"""
Estudo do registo (Parte 1, questões "A analisar"), nas cenas com ground truth.

    ./analysis/registration_study.py --scenes_dir <pasta> [--only cena1 cena2]
                                     [--crop_max_depth 1.6] [--params p.json]

Para cada cena corre o registo UMA vez e compara, com as mesmas transformações
entre pares:
  - "chain": só encadear os pares consecutivos (T_0_1 · T_1_2 · ...);
  - "pose_graph": o par última -> primeira fecha o ciclo e o grafo distribui o erro.
Mostra também o erro do fecho do ciclo, isto é, quanto a última imagem fica
desalinhada da primeira quando só se encadeia.

Com --crop_max_depth (ex.: 1.6 m) o ICP usa só os pontos perto da câmara
(mesa e caixas, sem o fundo), para responder a "o que acontece ao ICP se
retirar o fundo?".

Escreve a tabela no ecrã e em results/registration_study.md.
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
from evaluation.metrics import camera_errors  # noqa: E402
from evaluation.report import markdown_table  # noqa: E402
from saviboxes.parameters import load_parameters  # noqa: E402
from saviboxes.registration import propagate_poses, register_scene  # noqa: E402
from saviboxes.scene_io import load_scene  # noqa: E402


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Estudo do registo (chain vs pose graph)")
    parser.add_argument("--scenes_dir", required=True)
    parser.add_argument("--only", nargs="*", default=None, help="só estas cenas")
    parser.add_argument("--params", default=None)
    parser.add_argument("--crop_max_depth", type=float, default=None,
                        help="(análise) usa só pontos com z < este valor no ICP")
    parser.add_argument("--output", default=str(REPO_DIR / "results" / "registration_study.md"))
    return parser.parse_args(argv)


def error_stats(poses, ground_truth):
    rows = camera_errors(poses, ground_truth)
    translations = [r["translation_mm"] for r in rows]
    rotations = [r["rotation_deg"] for r in rows]
    return {"mean_mm": float(np.mean(translations)), "max_mm": float(np.max(translations)),
            "mean_deg": float(np.mean(rotations)), "max_deg": float(np.max(rotations))}


def study_scene(scene_folder, params):
    scene = load_scene(scene_folder)
    ground_truth = load_ground_truth(scene_folder)
    start = time.perf_counter()
    params.registration.method = "pose_graph"
    result = register_scene(scene, params)
    seconds = time.perf_counter() - start

    chain = propagate_poses(scene.image_names, scene.camera0_name, result.pairs)
    for name in scene.image_names:
        chain.setdefault(name, np.eye(4))
    chain_stats = error_stats(chain, ground_truth)
    graph_stats = error_stats(result.poses, ground_truth)
    return {
        "scene": Path(scene_folder).name,
        "pairs_ok": f"{len(result.pairs)}/{len(scene.image_names)}",
        **{f"chain_{k}": v for k, v in chain_stats.items()},
        **{f"graph_{k}": v for k, v in graph_stats.items()},
        "loop_mm": result.loop_closure_error_mm,
        "loop_deg": result.loop_closure_error_deg,
        "seconds": seconds,
    }


COLUMNS = [("scene", "Cena"), ("pairs_ok", "Pares aceites"),
           ("chain_mean_mm", "Cadeia: média (mm)"), ("chain_max_mm", "Cadeia: máx (mm)"),
           ("chain_max_deg", "Cadeia: máx (°)"),
           ("graph_mean_mm", "Grafo: média (mm)"), ("graph_max_mm", "Grafo: máx (mm)"),
           ("graph_max_deg", "Grafo: máx (°)"),
           ("loop_mm", "Fecho do ciclo (mm)"), ("loop_deg", "Fecho do ciclo (°)"),
           ("seconds", "Tempo (s)")]


def main(argv=None):
    args = parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="[%(levelname)s] %(message)s")
    scenes = [p for p in sorted(Path(args.scenes_dir).iterdir())
              if p.is_dir() and has_ground_truth(p) and (not args.only or p.name in args.only)]
    rows = []
    for scene_folder in scenes:
        params = load_parameters(args.params)
        if args.crop_max_depth:
            params.registration.crop_max_depth = args.crop_max_depth
        print(f"{scene_folder.name} ...", flush=True)
        try:
            rows.append(study_scene(scene_folder, params))
        except Exception as error:  # noqa: BLE001
            print(f"  falhou: {type(error).__name__}: {error}")
            rows.append({"scene": scene_folder.name, "pairs_ok": "erro"})

    title = "Estudo do registo" + (f" (só pontos com z < {args.crop_max_depth} m)"
                                   if args.crop_max_depth else " (nuvem completa)")
    table = f"## {title}\n\n" + markdown_table(rows, COLUMNS, decimals=2)
    print("\n" + table)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(table + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
