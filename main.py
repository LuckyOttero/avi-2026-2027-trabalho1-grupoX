#!/usr/bin/env python3
"""
SAVIBoxes - programa principal (interface do enunciado).

    ./main.py --scene <pasta_da_cena> --num_boxes N [--output result.json]
              [--params params.json] [--verbose]

Escreve o result.json com a pose de cada câmara (T_camera0_camera) e a pose e
as dimensões de cada caixa (T_camera0_box, length, width, height).

Robustez (pensada para o dia da apresentação):
  1. escreve logo à partida um result.json válido, com valores provisórios;
  2. corre o pipeline e volta a escrever o ficheiro depois de cada etapa que o melhora;
  3. antes de cada escrita, corrige elemento a elemento o que for inválido;
  4. a escrita é atómica, por isso nunca fica um JSON a meio;
  5. qualquer exceção é apanhada: o programa termina sempre com um result.json válido.
"""

import argparse
import json
import logging
import sys
import time
from pathlib import Path

from saviboxes.parameters import Parameters, load_parameters
from saviboxes.result_io import (SceneResult, complete_boxes, fallback_camera_poses,
                                 result_to_dict, sanitize_result, validate_result_dict,
                                 write_result_atomic)
from saviboxes.scene_io import CAMERA0_NAME, list_image_names, load_scene

RESULT_FILENAME = "result.json"
RUN_LOG_FILENAME = "run_log.json"

log = logging.getLogger("main")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="SAVIBoxes: pose e dimensões de caixas a partir de RGB-D")
    parser.add_argument("--scene", required=True, help="pasta da cena")
    parser.add_argument("--num_boxes", required=True, type=int, help="número de caixas na cena")
    parser.add_argument("--output", default=None,
                        help=f"caminho do resultado (por omissão: <scene>/{RESULT_FILENAME})")
    parser.add_argument("--params", default=None,
                        help="JSON com parâmetros a alterar (ver saviboxes/parameters.py)")
    parser.add_argument("--verbose", action="store_true", help="mostra mensagens de debug")
    return parser.parse_args(argv)


class ResultWriter:
    """Escreve o result.json, sempre válido, quantas vezes for preciso."""

    def __init__(self, output_path, image_names, num_boxes, params):
        self.output_path = Path(output_path)
        self.image_names = image_names
        self.num_boxes = num_boxes
        self.params = params
        self.last_result = None

    def write(self, result):
        clean, warnings = sanitize_result(result, self.image_names, self.num_boxes,
                                          self.params.fallback)
        for warning in warnings:
            log.warning("Corrigido antes de escrever: %s", warning)
        result_dict = result_to_dict(clean)
        problems = validate_result_dict(result_dict, self.num_boxes, self.image_names)
        if problems:
            # Não devia acontecer depois do sanitize; se acontecer, mantém o ficheiro anterior.
            log.error("Resultado inválido, não foi escrito: %s", problems)
            return
        write_result_atomic(result_dict, self.output_path)
        self.last_result = clean
        log.info("Escrito %s (%d câmaras, %d caixas)", self.output_path,
                 len(clean.cameras), len(clean.boxes))


def provisional_result(image_names, num_boxes, params):
    """Resultado provisório: câmaras na identidade e caixas de recurso."""
    return SceneResult(cameras=fallback_camera_poses(image_names),
                       boxes=complete_boxes([], num_boxes, params.fallback))


def write_run_log(path, args, reports, total_seconds, result):
    """Guarda o que correu bem/mal em cada etapa (útil para debug e para o README)."""
    run_log = {
        "scene": str(args.scene),
        "num_boxes": args.num_boxes,
        "total_seconds": round(total_seconds, 2),
        "stages": [{**vars(r), "seconds": round(r.seconds, 3)} for r in reports],
        "box_sources": [b.source for b in result.boxes] if result else [],
    }
    with open(path, "w") as f:
        json.dump(run_log, f, indent=2, ensure_ascii=False)


def main(argv=None):
    args = parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="[%(levelname)s] %(name)s: %(message)s")
    start = time.perf_counter()

    num_boxes = max(0, args.num_boxes)
    output_path = Path(args.output) if args.output else Path(args.scene) / RESULT_FILENAME

    # Parâmetros: um JSON errado não pode impedir a escrita do resultado.
    try:
        params = load_parameters(args.params)
    except Exception as error:  # noqa: BLE001
        log.error("Erro a ler %s (%s); a usar os parâmetros por omissão", args.params, error)
        params = Parameters()

    # 1. Resultado provisório imediato.
    image_names = list_image_names(args.scene) or [CAMERA0_NAME]
    writer = ResultWriter(output_path, image_names, num_boxes, params)
    writer.write(provisional_result(image_names, num_boxes, params))

    # 2. Pipeline (que já trata as falhas de cada etapa) + rede de segurança extra.
    reports = []
    try:
        from saviboxes.pipeline import run_pipeline
        scene = load_scene(args.scene)
        result, reports = run_pipeline(scene, num_boxes, params, on_progress=writer.write)
        writer.write(result)
    except Exception as error:  # noqa: BLE001
        log.exception("O pipeline falhou (%s); fica o último resultado válido", error)

    # 3. Log da execução (não é essencial: se falhar, só avisa).
    total = time.perf_counter() - start
    try:
        write_run_log(output_path.parent / RUN_LOG_FILENAME, args, reports, total, writer.last_result)
    except Exception as error:  # noqa: BLE001
        log.warning("Não foi possível escrever o run_log: %s", error)

    log.info("Concluído em %.1f s", total)
    return 0


if __name__ == "__main__":
    sys.exit(main())
