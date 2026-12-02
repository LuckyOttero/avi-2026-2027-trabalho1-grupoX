# Configurações das cenas usadas

Para além das configurações do simulador (`simulator/configs/level_*.json`), usámos estas, para casos que
as configurações fornecidas não cobrem:

| Ficheiro | Caso |
|---|---|
| `level_3_stacked.json` | Nível 3: uma caixa empilhada sobre outra, rodadas entre si |
| `level_3_three.json` | Nível 3: três caixas da mesma cor encostadas em fila, de dimensões diferentes |
| `level_4_mixed.json` | Nível 4: quatro cores, uma caixa empilhada, uma rodada e uma separada |

Para gerar as cenas (dentro da pasta `simulator`; as configurações usam o `base.json` dessa pasta):

```bash
cp <repo>/scene_configs/level_*.json configs/
./savi_box_simulator.py --batch configs/level_3_stacked.json configs/level_3_three.json configs/level_4_mixed.json
./savi_box_simulator.py --batch configs/level_3_stacked.json configs/level_3_three.json configs/level_4_mixed.json --no_noise
```

## Teste de stress (`stress/`)

13 cenas fora do conjunto de desenvolvimento, para ver onde o sistema falha antes do dia da apresentação
(resultados no README principal, "Limitações conhecidas"). As configurações usam o `base.json` do simulador
e algumas mudam-no (número de câmaras, tamanho da mesa, `exposure_changes`). O `num_boxes.json` dá o número
de caixas de cada cena, como no dia da apresentação.

```bash
# dentro da pasta simulator
mkdir -p configs/stress && cp <repo>/scene_configs/stress/s*.json configs/stress/ && cp configs/base.json configs/stress/
./savi_box_simulator.py --batch configs/stress/s*.json --output scenes_stress

# dentro do repositório
./run_all_scenes.py --scenes_dir <simulator>/scenes_stress --num_boxes_file scene_configs/stress/num_boxes.json \
                    --output_dir /tmp/stress --evaluate
```
