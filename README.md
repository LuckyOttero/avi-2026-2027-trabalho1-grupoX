# savi-2026-2027-trabalho1-grupoX

SAVIBoxes: estimação da pose e das dimensões de caixas sobre uma mesa, a partir de várias imagens RGB-D.

> README em construção. As secções da abordagem, dos resultados e das questões "A analisar" vão ser acrescentadas à medida que cada parte for implementada.

## Utilização

```bash
pip install -r requirements.txt

# Uma cena (interface do enunciado). Por omissão escreve <cena>/result.json
./main.py --scene <pasta_da_cena> --num_boxes 3
./main.py --scene <pasta_da_cena> --num_boxes 3 --output results/minha_cena/result.json

# Avaliação contra o ground truth (só nas cenas de desenvolvimento)
./evaluate.py --scene <pasta_da_cena> [--result <result.json>] [--save avaliacao.json]

# Todas as cenas de uma pasta -> results/<cena>/result.json + results/summary.md
./run_all_scenes.py --scenes_dir <pasta> --num_boxes_file num_boxes.json   # dia da apresentação
./run_all_scenes.py --scenes_dir <pasta> --num_boxes_from_config --evaluate  # desenvolvimento

# Testes
python -m pytest -v
```

## Estrutura

```
main.py              interface do enunciado; escreve sempre um result.json válido
evaluate.py          avaliação de um result.json (o único ponto que lê o ground_truth.json)
run_all_scenes.py    corre o main.py em todas as cenas de uma pasta (subprocesso + timeout)
saviboxes/           pipeline de ESTIMAÇÃO (nunca importa evaluation/)
  parameters.py      todos os parâmetros, num só sítio
  scene_io.py        leitura da cena (imagens, intrínsecos, nuvens)
  result_io.py       construção, validação e escrita atómica do result.json
  geometry.py        transformações e conversão caixa <-> matriz 4x4
  pipeline.py        encadeamento das etapas, com fallback
  registration.py    Parte 1: registo
  segmentation.py    Parte 2: segmentação
  baseline_bbox.py   Parte 3: método base (bounding box)
  fitting.py         Parte 3: ajuste por otimização
  visualization.py   visualizações
evaluation/          AVALIAÇÃO
  ground_truth.py    leitura do ground_truth.json
  metrics.py         erros das câmaras, IoU 3D, simetrias, associação
  report.py          tabelas em Markdown
tests/               testes (avaliação, main, runner, separação estimação/avaliação)
results/             result.json de cada cena
```

## Convenções

- `T_A_B` transforma pontos de B para A: `p_A = T_A_B · p_B`.
- Câmara: x para a direita, y para baixo, z para a frente. Todas as poses estão no referencial da `camera0` (imagem 000).
- Caixa: origem no centro, x ao longo de `length`, y ao longo de `width`, z ao longo de `height`, a apontar para cima.
- Na avaliação, as caixas passam para o referencial do mundo (origem no centro do tampo, z para cima), com `T_world_box = T_world_camera0 · T_camera0_box`.
