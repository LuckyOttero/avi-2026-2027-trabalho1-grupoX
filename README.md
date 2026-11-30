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

# Testes (o teste do registo numa cena real só corre com SAVI_SCENES_DIR definido)
python -m pytest -v
SAVI_SCENES_DIR=~/SAVI_26-27/Trabalho1/simulator/scenes python -m pytest -v

# Registo: nuvem agregada estimada vs verdadeira, e estudo cadeia vs grafo de poses
./evaluate.py --scene <pasta_da_cena> --result <result.json> --show_registration
./analysis/registration_study.py --scenes_dir <pasta>
./analysis/registration_study.py --scenes_dir <pasta> --crop_max_depth 1.6   # ICP sem o fundo

# Segmentação: precisão/recall (poses verdadeiras ou estimadas) e visualização
./analysis/segmentation_study.py --scenes_dir <pasta> [--poses result] [--show]
```

## Parte 1: Registo

Código: `saviboxes/registration.py`. Parâmetros: `RegistrationParams` em `saviboxes/parameters.py`.

### Abordagem

1. **Pré-processamento:** retirar pontos inválidos, downsampling por voxel a três escalas (4, 2 e 1 cm), remoção estatística de outliers e normais.
2. **Estimativa inicial**, para cada par de imagens consecutivas e para o par última → primeira, que fecha o ciclo. Geram-se vários candidatos:
   - **SIFT + profundidade + RANSAC:** cada keypoint é levado ao seu ponto 3D pela nuvem (os pontos do simulador projetam-se exatamente nos píxeis) e a transformação é estimada com RANSAC + Kabsch;
   - **FPFH + RANSAC (Open3D):** corre-se várias vezes, porque é aleatório.
3. **ICP colorido multi-escala** sobre a nuvem **completa**. Cada candidato é refinado na escala grosseira e fica o que tiver maior *score*: a fração de pontos com um vizinho próximo **e** de cor parecida. Os candidatos deixam de ser gerados assim que dois coincidem.
4. **Grafo de poses (Open3D):** os pares consecutivos e o par que fecha o ciclo são otimizados em conjunto, o que distribui o erro acumulado pelas câmaras.
5. **Agregação:** as nuvens, com a resolução original, são transformadas para a `camera0` e juntas.

### Decisões e alternativas testadas

| Alternativa | Resultado (cena level_4) | Porquê |
|---|---|---|
| Só SIFT + RANSAC | falha na maioria dos pares (2–24 inliers) | 45° entre câmaras vizinhas e textura repetitiva no chão de madeira |
| FPFH + ICP ponto-a-plano | rotação boa, mas a translação desliza até ~0.8 m | chão, paredes e tampo são planos: o ICP geométrico desliza ao longo deles sem que o erro aumente |
| FPFH + ICP **colorido** | 3–10 mm e ~0.1° por par | a cor resolve a ambiguidade geométrica |
| Escolher o candidato pelo *fitness* do Open3D | escolhe o candidato que deslizou | o candidato errado tem o mesmo fitness geométrico |
| Escolher pelo *score* com cor | escolhe sempre o certo | um candidato que deslizou tem a geometria certa mas as cores trocadas |

### Resultados (erro das câmaras em relação ao ground truth)

| Cena | Cadeia: máx | Grafo de poses: máx | Fecho do ciclo (cadeia) |
|---|---|---|---|
| level_4 (com ruído) | 10.2 mm / 0.27° | 10.5 mm / 0.17° | 10.4 mm / 0.35° |
| level_1 (com ruído) | 11.8 mm / 0.36° | 8.6 mm / 0.13° | 11.2 mm / 0.46° |
| level_4_no_noise | 2.3 mm / 0.09° | 2.3 mm / 0.06° | 2.2 mm / 0.11° |

A tabela de todas as cenas é gerada com `./analysis/registration_study.py --scenes_dir <pasta>` (escreve em `results/registration_study.md`).

### A analisar

- **O que acontece ao ICP se retirar o fundo e deixar apenas a mesa e as caixas?** Com `--crop_max_depth 1.6` (só pontos a menos de 1.6 m da câmara), na level_4 com ruído o erro sobe de ~10 mm para **167 mm e 7°**; sem ruído sobe para 26 mm (cadeia). A mesa e as caixas são quase só planos paralelos e perpendiculares entre si, por isso há direções em que o alinhamento pode deslizar ou rodar sem que a distância aos pontos aumente. São as paredes, os móveis e o chão que fixam essas direções.
- **O que acontece ao erro quando se encadeiam muitas imagens? A última alinha com a primeira?** O erro acumula-se: na cadeia, a última câmara fica a ~10 mm e ~0.35° da posição que devia ter para fechar o ciclo (2 mm sem ruído). O grafo de poses usa o par última → primeira para distribuir esse erro: o erro máximo de rotação desce (0.27° → 0.17° na level_4, 0.36° → 0.13° na level_1), e as últimas câmaras da cadeia, as que acumulam mais erro, são as que mais melhoram (na level_4, a câmara 007 passa de ~7 mm para ~2 mm).
- **Que efeito têm os erros de registo na nuvem agregada?** As superfícies vistas por várias câmaras ficam "duplicadas", desviadas umas das outras por alguns milímetros, e mais espessas. As arestas das caixas ficam difusas, o que vai afetar diretamente a estimativa das dimensões. Pode ver-se com `./evaluate.py --scene <cena> --show_registration`. A segmentação dá uma medida disto (Parte 2): na level_4, com as poses estimadas, só 70% dos pontos de cada caixa ficam a menos de 5 mm da caixa verdadeira (99% com as poses verdadeiras). Com uma margem de 10 mm, a percentagem volta a 95%.

## Parte 2: Segmentação

Código: `saviboxes/segmentation.py`. Parâmetros: `SegmentationParams`. Avaliação: `evaluation/segmentation_metrics.py`.

### Abordagem

0. **Região de interesse:** as câmaras estão à volta da mesa e a olhar para ela. O ponto mais próximo de todos os eixos óticos (mínimos quadrados) fica a ~2 cm do centro da mesa. Só se usam os pontos numa esfera de 1 m à volta desse ponto, o que tira logo o chão e as paredes. Segue-se o downsampling a 4 mm.
1. **Plano da mesa:** RANSAC (`segment_plane`). Dos inliers, fica o maior grupo do DBSCAN (o tampo), e o plano é reajustado a esse grupo por SVD. A normal é orientada para o lado das câmaras, que estão acima da mesa.
2. **Referencial da mesa:** origem no centro do tampo, z = normal, x ao longo do lado maior do retângulo de área mínima dos pontos do tampo (`cv2.minAreaRect`). Nas cenas testadas, a origem fica a 0.1–4.5 mm do centro verdadeiro do tampo e o eixo z a ~0.01° da vertical.
3. **Recorte:** pontos entre 5 mm e 50 cm acima da mesa e dentro dos limites do tampo.
4. **Clustering euclidiano** (DBSCAN, `eps` = 1.5 cm). Grupos com menos de 200 pontos são descartados.
5. **Cor (Nível 4):** se houver menos grupos do que caixas, o maior grupo é dividido em dois por k-means na **cromaticidade** (r, g) = (R, G)/(R+G+B), e repete-se. A divisão só é aceite se as duas cores médias estiverem a mais de 0.08. Caixas da mesma cor (Nível 3) ficam, por isso, num só grupo, e ficam para o ajuste por otimização separar.

### Decisões

- **Porquê a cromaticidade e não o RGB?** O topo e os lados da mesma caixa têm iluminação diferente: o RGB muda, mas a proporção entre os canais quase não muda. Com o RGB, o k-means podia separar o topo dos lados em vez de separar as caixas.
- **Porquê dividir pela cor só quando faltam grupos?** O número de caixas é conhecido. Se o clustering euclidiano já dá esse número (Nível 2), não há nada a separar. E não se força a divisão: se as cores não forem diferentes, o grupo fica inteiro.
- **Porque não procurar primeiro o chão, como no Exercício 4 da Parte 08?** A região de interesse já o tira. Dentro dela, o maior plano é o tampo.

### Resultados (com as poses verdadeiras, como pede o enunciado)

| Cena | Conjuntos / caixas | Cor usada | Precisão | Recall |
|---|---|---|---|---|
| level_1 | 1 / 1 | não | 0.99 | 0.96 |
| level_4 | 3 / 3 | sim | 0.98 | 0.95 |
| level_4_no_noise | 3 / 3 | sim | 0.99 | 0.95 |

A tabela de todas as cenas é gerada com `./analysis/segmentation_study.py --scenes_dir <pasta>` (escreve em `results/segmentation_study_gt.md`). O recall não chega a 1 por duas razões: os pontos a menos de 5 mm da mesa são cortados, e a margem de 5 mm da avaliação também conta como "da caixa" alguns pontos do tampo encostados a ela.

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
analysis/            estudos para as questões "A analisar"
tests/               testes (avaliação, main, runner, registo, separação estimação/avaliação)
results/             result.json de cada cena
```

## Convenções

- `T_A_B` transforma pontos de B para A: `p_A = T_A_B · p_B`.
- Câmara: x para a direita, y para baixo, z para a frente. Todas as poses estão no referencial da `camera0` (imagem 000).
- Caixa: origem no centro, x ao longo de `length`, y ao longo de `width`, z ao longo de `height`, a apontar para cima.
- Na avaliação, as caixas passam para o referencial do mundo (origem no centro do tampo, z para cima), com `T_world_box = T_world_camera0 · T_camera0_box`.
