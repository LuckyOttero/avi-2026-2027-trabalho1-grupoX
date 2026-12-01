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
