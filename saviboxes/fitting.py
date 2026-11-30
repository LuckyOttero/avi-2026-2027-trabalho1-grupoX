"""
Parte 3 - Método principal: ajuste das caixas por otimização (POR IMPLEMENTAR).

Plano (enunciado):
  - parâmetros por caixa, no referencial da mesa: x, y, z, yaw, length, width, height;
  - resíduo = distância de cada ponto à superfície da caixa que melhor o explica;
  - scipy.optimize.least_squares com as associações ponto-caixa recalculadas
    DENTRO da função objetivo (sem ciclo exterior);
  - loss robusta; estimativa inicial pensada; visualização da evolução.
"""


def fit_boxes(segmentation, num_boxes, params, initial_boxes=None):
    """Ajusta `num_boxes` caixas aos pontos segmentados.

    Args:
        segmentation: SegmentationResult
        num_boxes: número de caixas
        params: Parameters
        initial_boxes: estimativa inicial opcional (ex.: as bounding boxes)

    Returns:
        lista de BoxEstimate (source="optimization").
    """
    raise NotImplementedError("Ajuste por otimização ainda não implementado")
