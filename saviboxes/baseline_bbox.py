"""
Parte 3 - Método base: bounding box orientada do Open3D (POR IMPLEMENTAR).

Serve só de referência. Tem de ser tratado de forma justa (remover outliers)
e convertido para a convenção da caixa (z perpendicular à mesa, para cima).
"""


def fit_bounding_boxes(segmentation, num_boxes, params):
    """Uma caixa por cluster, a partir da bounding box orientada.

    Args:
        segmentation: saviboxes.segmentation.SegmentationResult
        num_boxes: número de caixas
        params: Parameters

    Returns:
        lista de saviboxes.result_io.BoxEstimate (source="bbox"), ordenada da
        mais para a menos fiável.
    """
    raise NotImplementedError("Bounding box (método base) ainda não implementada")
