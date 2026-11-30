"""
Tabelas de resultados em Markdown: leem-se bem no terminal e podem ser coladas
diretamente no README.
"""


def _format_value(value, decimals):
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.{decimals}f}"
    return str(value)


def markdown_table(rows, columns, decimals=2):
    """rows: lista de dicts; columns: lista de (chave, título)."""
    header = "| " + " | ".join(title for _, title in columns) + " |"
    separator = "|" + "|".join("---" for _ in columns) + "|"
    lines = [header, separator]
    for row in rows:
        lines.append("| " + " | ".join(_format_value(row.get(key), decimals) for key, _ in columns) + " |")
    return "\n".join(lines)


CAMERA_COLUMNS = [("image", "Imagem"), ("translation_mm", "Erro translação (mm)"),
                  ("rotation_deg", "Erro rotação (°)")]

BOX_COLUMNS = [("gt_index", "Caixa GT"), ("est_index", "Caixa est."), ("iou", "IoU 3D"),
               ("position_mm", "Posição (mm)"), ("z_mm", "z (mm)"), ("yaw_deg", "Yaw (°)"),
               ("length_mm", "Length (mm)"), ("width_mm", "Width (mm)"),
               ("height_mm", "Height (mm)"), ("tilt_deg", "Inclinação (°)")]


def format_scene_report(scene_name, evaluation):
    summary = evaluation["summary"]
    parts = [
        f"## {scene_name}",
        "",
        f"IoU 3D médio: **{_format_value(summary['mean_iou'], 3)}** "
        f"({summary['num_matched']}/{summary['num_gt_boxes']} caixas associadas, "
        f"{summary['num_estimated_boxes']} estimadas)",
        "",
        "### Câmaras",
        markdown_table(evaluation["cameras"], CAMERA_COLUMNS),
        "",
        "### Caixas (erros com sinal = estimado − verdadeiro)",
        markdown_table(evaluation["boxes"], BOX_COLUMNS),
    ]
    return "\n".join(parts)
