"""
Garante a separação entre ESTIMAÇÃO (saviboxes) e AVALIAÇÃO (evaluation):
  1. nenhum módulo de saviboxes importa o pacote evaluation;
  2. só o scene_io.py refere o nome "ground_truth.json" / "config.json" no código
     (e só para os declarar proibidos). Os docstrings e comentários não contam.
"""

import ast
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent.parent / "saviboxes"
FORBIDDEN_NAMES = ("ground_truth", "config.json")
ALLOWED_TO_MENTION = {"scene_io.py"}


def _docstring_nodes(tree):
    """Os nós de texto que são docstrings (não contam como uso dos ficheiros)."""
    nodes = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.ClassDef, ast.AsyncFunctionDef)):
            body = node.body
            if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant):
                nodes.add(id(body[0].value))
    return nodes


def test_estimation_never_imports_evaluation():
    for path in PACKAGE_DIR.glob("*.py"):
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [node.module or ""]
            else:
                continue
            assert not any(n.split(".")[0] == "evaluation" for n in names), \
                f"{path.name} importa o pacote evaluation"


def test_only_scene_io_mentions_ground_truth_files():
    for path in PACKAGE_DIR.glob("*.py"):
        if path.name in ALLOWED_TO_MENTION:
            continue
        tree = ast.parse(path.read_text())
        docstrings = _docstring_nodes(tree)
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in docstrings:
                assert not any(f in node.value for f in FORBIDDEN_NAMES), \
                    f"{path.name} refere {node.value!r}"
