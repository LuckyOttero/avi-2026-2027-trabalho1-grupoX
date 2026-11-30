"""
Testes do main.py: o result.json tem de existir e ser válido em QUALQUER situação.
"""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import main
from saviboxes.parameters import Parameters
from saviboxes.result_io import (BoxEstimate, SceneResult, sanitize_result,
                                 validate_result_dict)

REPO_DIR = Path(__file__).resolve().parent.parent
NUM_IMAGES = 4


@pytest.fixture
def fake_scene(tmp_path):
    """Cena com a estrutura do enunciado, mas ficheiros vazios (as etapas ainda são stubs)."""
    scene = tmp_path / "scene"
    (scene / "point_clouds").mkdir(parents=True)
    (scene / "rgb").mkdir()
    for i in range(NUM_IMAGES):
        (scene / "point_clouds" / f"{i:03d}.ply").touch()
        (scene / "rgb" / f"{i:03d}.png").touch()
    (scene / "intrinsics.json").write_text(json.dumps(
        {"width": 640, "height": 480, "fx": 525.0, "fy": 525.0, "cx": 319.5, "cy": 239.5}))
    return scene


def read_and_validate(path, num_boxes, image_names=None):
    with open(path) as f:
        result = json.load(f)
    assert validate_result_dict(result, num_boxes, image_names) == []
    return result


@pytest.mark.parametrize("num_boxes", [0, 1, 3, 4])
def test_valid_result_with_requested_number_of_boxes(fake_scene, num_boxes):
    assert main.main(["--scene", str(fake_scene), "--num_boxes", str(num_boxes)]) == 0
    names = [f"{i:03d}" for i in range(NUM_IMAGES)]
    result = read_and_validate(fake_scene / "result.json", num_boxes, names)
    camera0 = next(c for c in result["cameras"] if c["image"] == "000")
    assert np.allclose(camera0["T_camera0_camera"], np.eye(4))


def test_box_z_axis_points_up_in_camera0(fake_scene):
    """Caixa provisória: z da caixa = -y da câmara (para cima)."""
    main.main(["--scene", str(fake_scene), "--num_boxes", "1"])
    box = read_and_validate(fake_scene / "result.json", 1)["boxes"][0]
    z_axis = np.array(box["T_camera0_box"])[:3, 2]
    assert np.allclose(z_axis, [0, -1, 0])


def test_output_option(fake_scene, tmp_path):
    output = tmp_path / "out" / "r.json"
    main.main(["--scene", str(fake_scene), "--num_boxes", "2", "--output", str(output)])
    read_and_validate(output, 2)


def test_missing_scene_still_writes_valid_result(tmp_path):
    output = tmp_path / "result.json"
    assert main.main(["--scene", str(tmp_path / "nao_existe"), "--num_boxes", "2",
                      "--output", str(output)]) == 0
    read_and_validate(output, 2, ["000"])


def test_bad_params_file_uses_defaults(fake_scene, tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text('{"registration": {"nao_existe": 1}}')
    main.main(["--scene", str(fake_scene), "--num_boxes", "2", "--params", str(bad)])
    read_and_validate(fake_scene / "result.json", 2)


def test_command_line_exactly_as_in_assignment(fake_scene):
    """O comando do enunciado, num processo à parte."""
    completed = subprocess.run([sys.executable, "main.py", "--scene", str(fake_scene), "--num_boxes", "3"],
                               cwd=REPO_DIR, capture_output=True, text=True)
    assert completed.returncode == 0, completed.stderr
    read_and_validate(fake_scene / "result.json", 3)


def test_sanitize_replaces_only_invalid_elements():
    good_T = np.eye(4)
    good_T[:3, 3] = [0.1, 0.2, 1.0]
    nan_T = np.eye(4)
    nan_T[0, 3] = np.nan
    result = SceneResult(
        cameras={"000": np.eye(4), "001": nan_T},
        boxes=[BoxEstimate(good_T, 0.3, 0.2, 0.1, "optimization"),
               BoxEstimate(good_T, -0.3, 0.2, 0.1, "optimization"),    # dimensão negativa
               BoxEstimate(nan_T, 0.3, 0.2, 0.1, "optimization")])     # NaN na pose
    clean, warnings = sanitize_result(result, ["000", "001", "002"], 3, Parameters().fallback)
    assert [b.source for b in clean.boxes] == ["optimization", "fallback", "fallback"]
    assert np.allclose(clean.cameras["001"], np.eye(4))
    assert "002" in clean.cameras           # câmara em falta acrescentada
    assert len(warnings) >= 3
