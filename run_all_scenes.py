#!/usr/bin/env python3
"""
Corre o main.py em todas as cenas de uma pasta (pensado para o dia da apresentação).

    ./run_all_scenes.py --scenes_dir <pasta> --num_boxes_file num_boxes.json
    ./run_all_scenes.py --scenes_dir <pasta> --ask_num_boxes --output_dir results_dia   # dia da apresentação
    ./run_all_scenes.py --scenes_dir <pasta> --num_boxes 3
    ./run_all_scenes.py --scenes_dir <pasta> --num_boxes_from_config --evaluate   # desenvolvimento

Para cada cena escreve results/<nome_da_cena>/result.json (+ run_log.json e main.log)
e, a partir do result.json guardado, duas imagens (show_result.py): imagens.png
(fotografias com as caixas projetadas) e vista.png (nuvem de cima e de lado).

Decisões:
  - cada cena corre num SUBPROCESSO, com exatamente o comando do enunciado.
    Um crash, uma fuga de memória ou um bloqueio numa cena não afeta as outras;
  - cada cena tem um tempo máximo (--timeout). Como o main.py escreve um
    resultado válido logo no início, mesmo uma cena interrompida fica com result.json;
  - no fim, o runner confirma que cada result.json é válido e, se não for,
    escreve ele próprio um resultado de recurso;
  - o número de caixas de cada cena é resolvido ANTES de correr qualquer cena,
    para não se descobrir um erro só a meio dos 20 minutos.

Número de caixas por cena (por ordem de prioridade):
  0. --ask_num_boxes: pergunta no terminal o número de cada cena que ainda não o
     tenha e grava as respostas no --num_boxes_file (por omissão
     <output_dir>/num_boxes.json). O número vem do README das cenas do dia;
  1. --num_boxes_file: JSON {"nome_da_cena": N, ...}
  2. --num_boxes_from_config: conta as caixas do config.json da cena. É um DADO
     do problema (o enunciado diz que o número é conhecido), não uma estimativa;
     só serve para as cenas de desenvolvimento, porque as do dia não têm config.json;
  3. --num_boxes: valor para todas as cenas que não tenham outro.
"""

import argparse
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from saviboxes.parameters import Parameters
from saviboxes.result_io import (SceneResult, complete_boxes, fallback_camera_poses, load_result,
                                 result_to_dict, validate_result_dict, write_result_atomic)
from saviboxes.scene_io import CAMERA0_NAME, list_image_names

REPO_DIR = Path(__file__).resolve().parent
MAIN_SCRIPT = REPO_DIR / "main.py"
DEFAULT_OUTPUT_DIR = REPO_DIR / "results"
DEFAULT_TIMEOUT_S = 300
SHOW_SCRIPT = REPO_DIR / "show_result.py"
IMAGES_TIMEOUT_S = 120            # as imagens nunca podem atrasar muito o dia
MAX_ASKED_BOXES = 20

# Bibliotecas de que o pipeline e a avaliação precisam (nome do módulo -> pacote pip).
REQUIRED_MODULES = {"numpy": "numpy", "scipy": "scipy", "cv2": "opencv-python",
                    "open3d": "open3d", "matplotlib": "matplotlib"}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Corre o main.py em todas as cenas de uma pasta")
    parser.add_argument("--scenes_dir", required=True, help="pasta com uma subpasta por cena")
    parser.add_argument("--output_dir", default=str(DEFAULT_OUTPUT_DIR),
                        help="onde escrever <cena>/result.json (por omissão: results/ no repo)")
    parser.add_argument("--num_boxes", type=int, default=None, help="número de caixas para todas as cenas")
    parser.add_argument("--num_boxes_file", default=None, help='JSON {"cena": N}')
    parser.add_argument("--ask_num_boxes", action="store_true",
                        help="pergunta o número de caixas de cada cena e grava-o no --num_boxes_file")
    parser.add_argument("--no_images", action="store_true",
                        help="não gera imagens.png / vista.png de cada cena")
    parser.add_argument("--num_boxes_from_config", action="store_true",
                        help="(desenvolvimento) número de caixas do config.json de cada cena")
    parser.add_argument("--params", default=None, help="JSON de parâmetros, passado ao main.py")
    parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT_S, help="segundos máximos por cena")
    parser.add_argument("--jobs", type=int, default=1, help="cenas a correr em paralelo")
    parser.add_argument("--only", nargs="*", default=None, help="corre só estas cenas (nomes)")
    parser.add_argument("--evaluate", action="store_true",
                        help="avalia as cenas que tiverem ground_truth.json")
    return parser.parse_args(argv)


# ---------------------------------------------------------------------------
# Verificação do ambiente
# ---------------------------------------------------------------------------

def check_dependencies():
    """Lista os pacotes pip em falta no Python que está a correr o runner.

    Importante porque o main.py NUNCA rebenta: se faltar uma biblioteca, a
    etapa que precisa dela falha em silêncio e a cena fica com o resultado de
    recurso. Sem este aviso, um venv errado passava despercebido.
    """
    import importlib
    missing = []
    for module, package in REQUIRED_MODULES.items():
        try:
            importlib.import_module(module)
        except ImportError:
            missing.append(package)
    return missing


# ---------------------------------------------------------------------------
# Descoberta das cenas e do número de caixas
# ---------------------------------------------------------------------------

def find_scenes(scenes_dir, only=None):
    """Subpastas com point_clouds/ ou rgb/, por ordem alfabética."""
    scenes = [p for p in sorted(Path(scenes_dir).resolve().iterdir())
              if p.is_dir() and ((p / "point_clouds").is_dir() or (p / "rgb").is_dir())]
    if only:
        scenes = [p for p in scenes if p.name in set(only)]
    return scenes


def ask_number(scene_name):
    """Pergunta no terminal até receber um inteiro entre 1 e MAX_ASKED_BOXES."""
    while True:
        answer = input(f"  Número de caixas da cena {scene_name}: ").strip()
        if answer.isdigit() and 1 <= int(answer) <= MAX_ASKED_BOXES:
            return int(answer)
        print(f"    Escreva um número inteiro entre 1 e {MAX_ASKED_BOXES}.")


def ask_num_boxes(scenes, args):
    """Pergunta o número das cenas que ainda não o têm no ficheiro, e grava o ficheiro.

    Assim o JSON é escrito pelo código (sem erros de formato) e, se for preciso
    correr outra vez, as respostas já lá estão.
    """
    path = Path(args.num_boxes_file or Path(args.output_dir) / "num_boxes.json")
    known = json.loads(path.read_text()) if path.exists() else {}
    unknown = [s.name for s in scenes if s.name not in known]
    if unknown:
        print("Número de caixas de cada cena (está no README das cenas):")
        for name in unknown:
            known[name] = ask_number(name)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(known, indent=2) + "\n")
        print(f"Gravado em {path}\n")
    args.num_boxes_file = str(path)


def resolve_num_boxes(scenes, args):
    """{nome_da_cena: N}. Termina com erro se faltar o número de alguma cena."""
    if args.ask_num_boxes:
        ask_num_boxes(scenes, args)
    from_file = {}
    if args.num_boxes_file:
        with open(args.num_boxes_file) as f:
            from_file = json.load(f)

    resolved, missing = {}, []
    for scene in scenes:
        if scene.name in from_file:
            resolved[scene.name] = int(from_file[scene.name])
        elif args.num_boxes_from_config and (scene / "config.json").exists():
            with open(scene / "config.json") as f:
                resolved[scene.name] = len(json.load(f)["boxes"])
        elif args.num_boxes is not None:
            resolved[scene.name] = args.num_boxes
        else:
            missing.append(scene.name)

    if missing:
        sys.exit(f"ERRO: não sei o número de caixas destas cenas: {missing}\n"
                 f"Use --num_boxes, --num_boxes_file ou --num_boxes_from_config.")
    return resolved


# ---------------------------------------------------------------------------
# Execução de uma cena
# ---------------------------------------------------------------------------

def write_emergency_result(scene, num_boxes, result_path):
    """Último recurso, quando o main.py não deixou um result.json válido."""
    image_names = list_image_names(scene) or [CAMERA0_NAME]
    result = SceneResult(cameras=fallback_camera_poses(image_names),
                         boxes=complete_boxes([], num_boxes, Parameters().fallback))
    write_result_atomic(result_to_dict(result), result_path)


def run_scene(scene, num_boxes, args):
    """Corre o main.py numa cena e garante um result.json válido. Devolve um dict de estado."""
    out_dir = Path(args.output_dir) / scene.name
    out_dir.mkdir(parents=True, exist_ok=True)
    result_path = out_dir / "result.json"

    command = [sys.executable, str(MAIN_SCRIPT), "--scene", str(scene),
               "--num_boxes", str(num_boxes), "--output", str(result_path)]
    if args.params:
        command += ["--params", args.params]

    status = {"scene": scene.name, "num_boxes": num_boxes, "status": "ok"}
    start = time.perf_counter()
    with open(out_dir / "main.log", "w") as log_file:
        try:
            completed = subprocess.run(command, stdout=log_file, stderr=subprocess.STDOUT,
                                       timeout=args.timeout, cwd=REPO_DIR)
            if completed.returncode != 0:
                status["status"] = f"exit {completed.returncode}"
        except subprocess.TimeoutExpired:
            status["status"] = "timeout"
    status["seconds"] = round(time.perf_counter() - start, 1)

    # Verificação final: o ficheiro existe e é válido?
    try:
        problems = validate_result_dict(load_result(result_path), num_boxes)
    except (OSError, json.JSONDecodeError) as error:
        problems = [str(error)]
    if problems:
        write_emergency_result(scene, num_boxes, result_path)
        status["status"] += " -> recurso do runner"
        status["problems"] = problems
    if not args.no_images:
        status["images"] = save_images(scene, result_path, out_dir)
    return status


def save_images(scene, result_path, out_dir):
    """imagens.png e vista.png a partir do result.json guardado. Uma falha aqui não estraga nada."""
    command = [sys.executable, str(SHOW_SCRIPT), "--scene", str(scene), "--result", str(result_path),
               "--save_dir", str(out_dir), "--no_window"]
    with open(out_dir / "images.txt", "w") as log_file:
        try:
            completed = subprocess.run(command, stdout=log_file, stderr=subprocess.STDOUT,
                                       timeout=IMAGES_TIMEOUT_S, cwd=REPO_DIR)
            return "ok" if completed.returncode == 0 else "falhou (ver images.txt)"
        except subprocess.TimeoutExpired:
            return "timeout"


def evaluate_if_possible(scene, args):
    """Avalia a cena se houver ground truth. Import local: o runner funciona sem a avaliação."""
    if not (scene / "ground_truth.json").exists():
        return None
    from evaluation.ground_truth import load_ground_truth
    from evaluation.metrics import evaluate_scene
    result = load_result(Path(args.output_dir) / scene.name / "result.json")
    evaluation = evaluate_scene(result, load_ground_truth(scene))
    with open(Path(args.output_dir) / scene.name / "evaluation.json", "w") as f:
        json.dump(evaluation, f, indent=2)
    return evaluation["summary"]


# ---------------------------------------------------------------------------
# Resumo
# ---------------------------------------------------------------------------

def summary_table(statuses):
    from evaluation.report import markdown_table
    columns = [("scene", "Cena"), ("num_boxes", "Caixas"), ("status", "Estado"),
               ("seconds", "Tempo (s)"), ("mean_iou", "IoU 3D médio"),
               ("mean_camera_translation_mm", "Câmaras: transl. média (mm)"),
               ("mean_camera_rotation_deg", "Câmaras: rot. média (°)")]
    rows = [{**s, "seconds": f"{s['seconds']:.1f}"} for s in statuses]
    return markdown_table(rows, columns, decimals=3)


def main(argv=None):
    args = parse_args(argv)
    # Caminhos absolutos: o main.py corre com cwd = pasta do repositório.
    args.output_dir = str(Path(args.output_dir).resolve())
    if args.params:
        args.params = str(Path(args.params).resolve())
    missing = check_dependencies()
    if missing:
        print(f"AVISO: faltam pacotes em {sys.executable}: {missing}\n"
              f"       Instale com: pip install -r requirements.txt\n"
              f"       Sem eles, as etapas que os usam caem no resultado de recurso.\n")

    scenes = find_scenes(args.scenes_dir, args.only)
    if not scenes:
        sys.exit(f"ERRO: não encontrei cenas em {args.scenes_dir}")
    num_boxes = resolve_num_boxes(scenes, args)
    print(f"{len(scenes)} cenas: " + ", ".join(f"{s.name} ({num_boxes[s.name]})" for s in scenes))

    statuses = []
    start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=max(1, args.jobs)) as pool:
        futures = {pool.submit(run_scene, s, num_boxes[s.name], args): s for s in scenes}
        for future in as_completed(futures):
            status = future.result()
            statuses.append(status)
            images = f", imagens: {status['images']}" if "images" in status else ""
            print(f"  [{len(statuses)}/{len(scenes)}] {status['scene']}: {status['status']} "
                  f"({status['seconds']} s{images})")

    statuses.sort(key=lambda s: s["scene"])
    if args.evaluate:
        scenes_by_name = {s.name: s for s in scenes}
        for status in statuses:
            try:
                summary = evaluate_if_possible(scenes_by_name[status["scene"]], args)
                if summary:
                    status.update(summary)
            except Exception as error:  # noqa: BLE001 - a avaliação nunca pode estragar os resultados
                status["evaluation_error"] = f"{type(error).__name__}: {error}"
                print(f"  AVISO: a avaliação de {status['scene']} falhou: {status['evaluation_error']}")

    table = summary_table(statuses)
    print(f"\nTotal: {time.perf_counter() - start:.1f} s\n")
    print(table)
    out_dir = Path(args.output_dir)
    (out_dir / "summary.md").write_text(table + "\n")
    with open(out_dir / "summary.json", "w") as f:
        json.dump(statuses, f, indent=2, ensure_ascii=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
