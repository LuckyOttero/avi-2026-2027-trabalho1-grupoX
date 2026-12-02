"""
Testes do run_all_scenes.py com cenas falsas (estrutura correta, ficheiros vazios).
"""

import json
import shutil
from pathlib import Path

import pytest

import run_all_scenes
from saviboxes.result_io import validate_result_dict

DATA_DIR = Path(__file__).parent / "data"


def make_scene(folder, num_images, ground_truth_from=None, num_boxes_in_config=None):
    (folder / "point_clouds").mkdir(parents=True)
    for i in range(num_images):
        (folder / "point_clouds" / f"{i:03d}.ply").touch()
    if ground_truth_from:
        shutil.copy(DATA_DIR / ground_truth_from / "ground_truth.json", folder / "ground_truth.json")
    if num_boxes_in_config is not None:
        (folder / "config.json").write_text(json.dumps({"boxes": [{}] * num_boxes_in_config}))


@pytest.fixture
def scenes_dir(tmp_path):
    root = tmp_path / "scenes"
    make_scene(root / "level_4", 8, ground_truth_from="level_4", num_boxes_in_config=3)
    make_scene(root / "level_3_rotated", 8, ground_truth_from="level_3_rotated", num_boxes_in_config=2)
    (root / "nao_e_cena").mkdir()           # pasta sem point_clouds/rgb: ignorada
    return root


def test_runs_all_scenes_and_evaluates(scenes_dir, tmp_path):
    out = tmp_path / "results"
    run_all_scenes.main(["--scenes_dir", str(scenes_dir), "--output_dir", str(out),
                         "--num_boxes_from_config", "--evaluate", "--jobs", "2"])
    for name, n in [("level_4", 3), ("level_3_rotated", 2)]:
        result = json.loads((out / name / "result.json").read_text())
        assert validate_result_dict(result, n) == []
        assert (out / name / "evaluation.json").exists()
    statuses = json.loads((out / "summary.json").read_text())
    assert [s["scene"] for s in statuses] == ["level_3_rotated", "level_4"]
    assert all("mean_iou" in s for s in statuses)


def test_num_boxes_file_has_priority(scenes_dir, tmp_path):
    numbers = tmp_path / "n.json"
    numbers.write_text(json.dumps({"level_4": 4}))
    out = tmp_path / "results"
    run_all_scenes.main(["--scenes_dir", str(scenes_dir), "--output_dir", str(out),
                         "--num_boxes_file", str(numbers), "--num_boxes", "1"])
    assert len(json.loads((out / "level_4" / "result.json").read_text())["boxes"]) == 4
    assert len(json.loads((out / "level_3_rotated" / "result.json").read_text())["boxes"]) == 1


def test_missing_num_boxes_stops_before_running(scenes_dir, tmp_path):
    with pytest.raises(SystemExit):
        run_all_scenes.main(["--scenes_dir", str(scenes_dir), "--output_dir", str(tmp_path / "r")])
    assert not (tmp_path / "r").exists()


def test_missing_dependency_is_reported(monkeypatch):
    monkeypatch.setitem(run_all_scenes.REQUIRED_MODULES, "modulo_que_nao_existe", "pacote-falso")
    assert "pacote-falso" in run_all_scenes.check_dependencies()


def test_evaluation_error_is_shown_not_swallowed(scenes_dir, tmp_path, monkeypatch, capsys):
    def broken(scene, args):
        raise ModuleNotFoundError("No module named 'scipy'")
    monkeypatch.setattr(run_all_scenes, "evaluate_if_possible", broken)
    out = tmp_path / "results"
    run_all_scenes.main(["--scenes_dir", str(scenes_dir), "--output_dir", str(out),
                         "--num_boxes_from_config", "--evaluate"])
    assert "AVISO: a avaliação de level_4 falhou" in capsys.readouterr().out
    # Os resultados continuam lá e válidos.
    assert validate_result_dict(json.loads((out / "level_4" / "result.json").read_text()), 3) == []


def test_ask_num_boxes_writes_the_file_and_reuses_it(scenes_dir, tmp_path, monkeypatch):
    """--ask_num_boxes: pergunta (repetindo se a resposta não for válida), grava o JSON e reutiliza-o."""
    out = tmp_path / "results"
    answers = iter(["abc", "0", "2", "3"])          # duas respostas inválidas, depois level_3_rotated, level_4
    monkeypatch.setattr("builtins.input", lambda prompt="": next(answers))
    args = run_all_scenes.parse_args(["--scenes_dir", str(scenes_dir), "--output_dir", str(out),
                                      "--ask_num_boxes"])
    scenes = run_all_scenes.find_scenes(scenes_dir)
    assert run_all_scenes.resolve_num_boxes(scenes, args) == {"level_3_rotated": 2, "level_4": 3}
    assert json.loads((out / "num_boxes.json").read_text()) == {"level_3_rotated": 2, "level_4": 3}

    # Segunda vez: já está tudo no ficheiro, não pergunta nada.
    monkeypatch.setattr("builtins.input", lambda prompt="": pytest.fail("não devia perguntar"))
    args = run_all_scenes.parse_args(["--scenes_dir", str(scenes_dir), "--output_dir", str(out),
                                      "--ask_num_boxes"])
    assert run_all_scenes.resolve_num_boxes(scenes, args) == {"level_3_rotated": 2, "level_4": 3}
