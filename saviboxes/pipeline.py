"""
Encadeamento das etapas do pipeline, com recurso (fallback) em cada uma.

    registo -> segmentação -> bounding box (método base)
                           -> otimização   (método principal; tem a sua própria estimativa
                                            inicial, porque a bbox vem alargada pelos extremos)

Regras:
  - cada etapa corre dentro de `_run_stage`, que apanha qualquer exceção;
  - se uma etapa falha, usa-se o melhor resultado que já existe:
        câmaras:  registo  -> identidade
        caixas:   otimização -> bounding box -> caixa provisória
  - os módulos de cada etapa só são importados dentro de `_run_stage`, para que
    um erro de import (ex.: Open3D) seja tratado como a falha de uma etapa e
    não rebente o programa;
  - depois de cada etapa que melhora o resultado chama-se `on_progress(result)`,
    para o main.py ir regravando o result.json.
"""

import logging
import time
import traceback
from dataclasses import dataclass

from saviboxes.result_io import SceneResult, complete_boxes, fallback_camera_poses

log = logging.getLogger(__name__)


@dataclass
class StageReport:
    """Registo do que aconteceu numa etapa (vai para o run_log.json)."""
    name: str
    ok: bool
    seconds: float
    error: str = ""


def _run_stage(name, function, reports, *args, **kwargs):
    """Corre uma etapa; devolve o seu resultado ou None se falhar."""
    start = time.perf_counter()
    try:
        value = function(*args, **kwargs)
        reports.append(StageReport(name, True, time.perf_counter() - start))
        log.info("Etapa '%s' OK (%.1f s)", name, reports[-1].seconds)
        return value
    except Exception as error:  # noqa: BLE001 - de propósito: nenhuma etapa pode rebentar o main
        reports.append(StageReport(name, False, time.perf_counter() - start,
                                   f"{type(error).__name__}: {error}"))
        log.warning("Etapa '%s' falhou: %s", name, reports[-1].error)
        log.debug(traceback.format_exc())
        return None


# Cada etapa importa o seu módulo só quando corre (ver docstring do módulo).

def _stage_registration(scene, params):
    from saviboxes.registration import register_cameras
    return register_cameras(scene, params)


def _stage_segmentation(scene, camera_poses, num_boxes, params):
    from saviboxes.segmentation import segment_objects
    return segment_objects(scene, camera_poses, num_boxes, params)


def _stage_bbox(segmentation, num_boxes, params):
    from saviboxes.baseline_bbox import fit_bounding_boxes
    return fit_bounding_boxes(segmentation, num_boxes, params)


def _stage_fitting(segmentation, num_boxes, params, initial_boxes):
    from saviboxes.fitting import fit_boxes
    return fit_boxes(segmentation, num_boxes, params, initial_boxes=initial_boxes)


def run_pipeline(scene, num_boxes, params, on_progress=None):
    """Corre o pipeline completo. Nunca lança exceções das etapas.

    Returns:
        (SceneResult com exatamente num_boxes caixas, lista de StageReport)
    """
    reports = []

    def publish(result):
        if on_progress is not None:
            on_progress(result)

    # --- Parte 1: registo ---------------------------------------------------
    cameras = _run_stage("registration", _stage_registration, reports, scene, params)
    if not cameras:
        cameras = fallback_camera_poses(scene.image_names)
    else:
        # Garante que nenhuma câmara fica de fora do result.json.
        for name, T in fallback_camera_poses(scene.image_names).items():
            cameras.setdefault(name, T)

    result = SceneResult(cameras=cameras,
                         boxes=complete_boxes([], num_boxes, params.fallback))
    publish(result)

    # --- Parte 2: segmentação ------------------------------------------------
    segmentation = _run_stage("segmentation", _stage_segmentation, reports,
                              scene, cameras, num_boxes, params)
    if segmentation is None:
        return result, reports

    # --- Parte 3: bounding box (método base, também serve de recurso) --------
    bbox_boxes = _run_stage("bbox", _stage_bbox, reports, segmentation, num_boxes, params)
    if bbox_boxes:
        result.boxes = complete_boxes(bbox_boxes, num_boxes, params.fallback)
        publish(result)

    # --- Parte 3: ajuste por otimização (método principal) -------------------
    fitted_boxes = _run_stage("fitting", _stage_fitting, reports,
                              segmentation, num_boxes, params, bbox_boxes)
    if fitted_boxes:
        result.boxes = complete_boxes(fitted_boxes, num_boxes, params.fallback)
        publish(result)

    return result, reports
