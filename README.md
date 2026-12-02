# savi-2026-2027-trabalho1-grupoX

SAVIBoxes: estimação da pose e das dimensões de caixas sobre uma mesa, a partir de várias imagens RGB-D.

O sistema tem três etapas:

1. **Registo** das câmaras: features 3D (FPFH) e 2D (SIFT) com RANSAC, ICP colorido na nuvem completa e grafo de poses.
2. **Segmentação** da nuvem agregada: mesa por RANSAC, referencial da mesa, recorte, clustering euclidiano e, no Nível 4, cor.
3. **Ajuste** de caixas por mínimos quadrados, com a associação ponto → caixa feita dentro da função objetivo. É comparado com a bounding box.

Os quatro níveis estão resolvidos. A exceção é o caso de caixas iguais e perfeitamente alinhadas (Nível 3), que mostramos ser impossível de resolver só com a geometria. Um teste de stress com 13 cenas fora do conjunto de desenvolvimento mostra até onde o sistema aguenta (ver "Limitações conhecidas").

![IoU 3D por cena](docs/iou_por_cena.png)

## Resultados globais (sistema completo)

O comando foi `./run_all_scenes.py --scenes_dir <pasta> --num_boxes_from_config --evaluate --jobs 2`, em 20 cenas: as 7 do enunciado e 3 extra (`scene_configs/`), cada uma com e sem ruído.

| Cena | Caixas | IoU 3D com ruído | IoU 3D sem ruído | Câmaras com ruído: média (mm / °) | Tempo com ruído (s) |
|---|---|---|---|---|---|
| level_1 | 1 | 0.94 | 0.99 | 4.9 / 0.17 | 38 |
| level_2 | 3 | 0.92 | 0.99 | 5.0 / 0.16 | 37 |
| level_3_aligned | 2 | 0.62 | 0.65 | 4.7 / 0.16 | 50 |
| level_3_heights | 2 | 0.94 | 0.99 | 5.6 / 0.19 | 49 |
| level_3_rotated | 2 | 0.93 | 0.99 | 4.7 / 0.16 | 54 |
| level_3_stacked | 2 | 0.92 | 0.99 | 5.4 / 0.13 | 50 |
| level_3_three | 3 | 0.84 | 0.98 | 8.4 / 0.18 | 87 |
| level_3_widths | 2 | 0.91 | 0.98 | 5.6 / 0.17 | 53 |
| level_4 | 3 | 0.91 | 0.99 | 6.0 / 0.16 | 45 |
| level_4_mixed | 4 | 0.86 | 0.99 | 7.7 / 0.16 | 50 |
| **média** | | **0.88** (0.91 sem a aligned) | **0.95** (0.99 sem a aligned) | 5.8 / 0.16 | 51 |

Os tempos são por cena, com duas cenas a correr em paralelo. As 20 cenas demoraram 422 s no total, num portátil com 16 threads. Os erros das câmaras sem ruído são 0.6–1.1 mm e 0.01–0.03°.

**De onde vem a perda de IoU com ruído?** O mesmo ajuste foi corrido com as poses verdadeiras e com as poses estimadas (`./analysis/fitting_study.py --poses gt|result`). O IoU médio por nível (cenas com e sem ruído) foi:

| Nível | Poses verdadeiras | Poses estimadas (sistema completo) |
|---|---|---|
| 1 | 1.00 | 0.96 |
| 2 | 1.00 | 0.96 |
| 3 | 0.94 | 0.90 |
| 4 | 0.99 | 0.94 |

Quase toda a perda vem do registo. Com o ruído, as câmaras ficam a ~5–8 mm da posição verdadeira, e cada face de uma caixa aparece deslocada pelo erro das câmaras que a veem (ver a figura da Parte 1). Por isso o comprimento e a largura ficam com 4–10 mm de erro, contra menos de 1 mm com as poses verdadeiras. O resto vem da `level_3_aligned`, que é impossível (Parte 3). Numa caixa de 20 × 20 cm, 5 mm a mais no comprimento e na largura já custam ~0.05 de IoU.

## Utilização

```bash
pip install -r requirements.txt

# Uma cena (interface do enunciado). Por omissão escreve <cena>/result.json
./main.py --scene <pasta_da_cena> --num_boxes 3
./main.py --scene <pasta_da_cena> --num_boxes 3 --output results/minha_cena/result.json

# Configuração rápida, para testar alterações (~metade do tempo, IoU ~0.03-0.05 mais baixo).
# No dia da apresentação usar a configuração normal (sem --params).
./main.py --scene <pasta_da_cena> --num_boxes 3 --params params/rapido.json
./run_all_scenes.py --scenes_dir <pasta> --num_boxes_from_config --evaluate --only level_4 --params params/rapido.json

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

# Nível 4: (a) cor + bbox, (b) cor + ajuste, (c) cor na função objetivo, com cores erradas
./analysis/color_study.py --scenes_dir <pasta>

# Ajuste: bounding box vs otimização (tabelas por nível), evolução do ajuste, casos impossíveis
./analysis/fitting_study.py --scenes_dir <pasta> [--poses result] [--only <cena> --show]
./analysis/seam_scan.py --scenes_dir <pasta>

# Figuras deste README (docs/*.png)
./analysis/make_figures.py --scenes_dir <pasta> [--only registo segmentacao ajuste evolucao iou]

# Ver um resultado guardado (janela 3D) e/ou gravar imagens.png e vista.png
./show_result.py --scene <cena> --result <result.json> [--save_dir <pasta> --no_window] [--with_gt]
```

## Dia da apresentação

As 5 cenas são publicadas no repositório da disciplina (`Trabalho1/cenas_dia_apresentacao`), sem `ground_truth.json` nem `config.json`. O número de caixas de cada cena está no README dessa pasta, e o runner pergunta-o e grava-o.

```bash
# 1. Buscar as cenas (repositório da disciplina; as cenas NÃO vão para o repositório do grupo)
cd ~/SAVI_26-27 && git pull

# 2. Correr todas as cenas: pergunta o número de caixas de cada uma (README das cenas),
#    grava results_dia/num_boxes.json, corre o main.py em cada cena e grava as imagens
cd ~/projetos/savi/<repositório> && source ../.venv/bin/activate
./run_all_scenes.py --scenes_dir ~/SAVI_26-27/Trabalho1/cenas_dia_apresentacao \
                    --ask_num_boxes --output_dir results_dia --jobs 2

# 3. Enviar (só os resultados: result.json, imagens, logs; nunca as cenas)
git add results_dia
git commit -m "Resultados das cenas do dia da apresentação"
git push
```

Para cada cena fica em `results_dia/<cena>/`:

- `result.json`: o resultado pedido;
- `imagens.png`: as fotografias das câmaras com as caixas estimadas projetadas por cima. Mostra ao mesmo tempo o registo (as caixas batem certo em todas as câmaras?) e o ajuste;
- `vista.png`: a nuvem agregada de cima e de lado, com as dimensões de cada caixa;
- `run_log.json` e `main.log`: o que correu em cada etapa, e o tempo de cada uma.

**Mostrar um resultado sem voltar a correr** (junta as nuvens com as poses guardadas, em segundos):

```bash
./show_result.py --scene ~/SAVI_26-27/Trabalho1/cenas_dia_apresentacao/<cena> --result results_dia/<cena>/result.json
./show_result.py --scene <cena_de_desenvolvimento> --result results/<cena>/result.json --with_gt   # com as verdadeiras
```

**Voltar ao commit registado** (instruções do professor; o ramo principal é o `main`):

```bash
git stash -u && git fetch && git checkout <commit>     # apresentar a partir daqui ("detached HEAD" é normal)
git checkout main && git stash pop                       # no fim
```

O que garante que há sempre um `result.json` válido:

- **No `main.py`:** escreve primeiro um resultado provisório e vai-o substituindo à medida que cada etapa termina. Se uma etapa falhar, fica com o melhor resultado até aí: o ajuste falha → bounding box; a segmentação falha → caixas por omissão em frente à câmara.
- **No runner:** corre cada cena num subprocesso com timeout. Se o resultado não existir ou for inválido, escreve um de emergência. Se as imagens falharem, o resultado não é afetado.
- **Se faltar tempo:** `--params params/rapido.json` reduz o tempo para cerca de metade.

## Parte 1: Registo

Código: `saviboxes/registration.py`. Parâmetros: `RegistrationParams` em `saviboxes/parameters.py`.

### Abordagem

1. **Pré-processamento:** retirar os pontos inválidos, fazer downsampling por voxel a três escalas (4, 2 e 1 cm), remover outliers (filtro estatístico) e estimar as normais.
2. **Estimativa inicial**, para cada par de imagens consecutivas e para o par última → primeira, que fecha o ciclo. Geram-se vários candidatos:
   - **SIFT + profundidade + RANSAC:** cada keypoint é levado ao seu ponto 3D pela nuvem (os pontos do simulador projetam-se exatamente nos píxeis), e a transformação é estimada com RANSAC + Kabsch;
   - **FPFH + RANSAC (Open3D):** corre-se várias vezes, porque é aleatório.
3. **ICP colorido multi-escala** sobre a nuvem **completa**. Cada candidato é refinado na escala grosseira e fica o que tiver maior *score*: a fração de pontos que têm um vizinho próximo **e** de cor parecida. Os candidatos deixam de ser gerados assim que dois coincidem. Os pares com *score* < 0.18 são rejeitados e repetidos só com ICP, a partir da composição do resto do anel.
4. **Grafo de poses (Open3D):** os pares consecutivos e o par que fecha o ciclo são otimizados em conjunto, o que distribui o erro acumulado pelas câmaras.
5. **Agregação:** as nuvens, na resolução original, são transformadas para a `camera0` e juntas.

### Decisões e alternativas testadas

| Alternativa | Resultado (cena level_4) | Porquê |
|---|---|---|
| Só SIFT + RANSAC | falha na maioria dos pares (2–24 inliers) | há 45° entre câmaras vizinhas e o chão de madeira tem textura repetitiva |
| FPFH + ICP ponto-a-plano | rotação boa, mas a translação desliza até ~0.8 m | o chão, as paredes e o tampo são planos: o ICP geométrico desliza ao longo deles sem que o erro aumente |
| FPFH + ICP **colorido** | 3–10 mm e ~0.1° por par | a cor resolve a ambiguidade geométrica |
| Escolher o candidato pelo *fitness* do Open3D | escolhe o candidato que deslizou | o candidato errado tem o mesmo fitness geométrico |
| Escolher pelo *score* com cor | escolhe sempre o certo | um candidato que deslizou tem a geometria certa, mas as cores trocadas |
| `lambda_geometric` do ICP colorido = 0.968 (Open3D) | 5–12 mm por par com ruído | a cor está ~0.7 px desalinhada da profundidade e puxa a translação; com 0.99 o erro médio das câmaras desce (ex.: 11.4 → 7.7 mm na `level_4_mixed`); com 0.999 a geometria volta a deslizar |
| Aceitar pares com *score* ≥ 0.10 | um par errado (0.7 m) foi aceite com 0.13 | os pares certos têm 0.26–0.46 e os errados ≤ 0.14, por isso o limiar ficou em 0.18 |
| Par rejeitado (`level_3_three`, 0 ← 1: FPFH e SIFT falham sempre) | a câmara 1 ficava ligada pelo caminho mais longo do anel, sem fecho de ciclo: 13.9 mm de erro médio | nova tentativa só com ICP, a partir da composição do resto do anel (0 → 7 → … → 1): 3.5 mm nesse par, 8.4 mm de média |
| (custo do ponto anterior) | com `lambda_geometric` = 0.99 a rotação das câmaras piora ligeiramente (ex.: 0.07° → 0.17° na `level_1`) | troca aceite: a translação melhora mais, e o IoU médio das cenas com ruído sobe (+0.01; +0.08 na `level_3_three`) |
| Arestas extra a dois passos (0-2, 1-3, …) no grafo | +60% de tempo, erro igual ou ligeiramente pior | desligadas (`skip_one_edges`); ficam como opção |

### Resultados (erro das câmaras em relação ao ground truth)

Os números são de `./analysis/registration_study.py`, com os mesmos pares nas duas colunas. As tabelas por cena estão em `results/registration_study.md`. Todos os pares foram aceites em todas as cenas (8/8).

| Cenas (10 de cada) | Cadeia: média / máx | Grafo de poses: média / máx | Fecho do ciclo (cadeia) | Tempo do registo |
|---|---|---|---|---|
| com ruído | 9.0 / 13.2 mm, máx 0.50° | **5.8 / 10.2 mm**, máx **0.28°** | 14.7 mm / 0.52° | 29 s |
| sem ruído | 1.1 / 1.7 mm, máx 0.05° | **0.8 / 1.3 mm**, máx **0.04°** | 1.6 mm / 0.06° | 15 s |

![Registo](docs/registo.png)

### A analisar

- **O que acontece ao ICP se retirar o fundo e deixar apenas a mesa e as caixas?** Com `--crop_max_depth 1.6` (só os pontos a menos de 1.6 m da câmara), na level_4 com ruído o erro sobe de ~10 mm para **167 mm e 7°**; sem ruído sobe para 26 mm (cadeia). A mesa e as caixas são quase só planos paralelos e perpendiculares entre si, por isso há direções em que o alinhamento pode deslizar ou rodar sem que a distância aos pontos aumente. São as paredes, os móveis e o chão que fixam essas direções.
- **O que acontece ao erro quando se encadeiam muitas imagens? A última alinha com a primeira?** Não alinha: o erro acumula-se ao longo da cadeia. Na figura (a), na cadeia o erro cresce de câmara para câmara: 5.7 mm na 001, 12.7 mm na 007. Com o grafo, as últimas câmaras ficam também ligadas à 000 pelo fecho do ciclo, e o maior erro passa para o meio do anel (005). Quando só se encadeia, a última câmara fica, em média, a 14.7 mm e 0.52° da posição que devia ter para fechar o ciclo (1.6 mm sem ruído). O grafo de poses usa o par última → primeira para distribuir esse erro. O erro médio desce de 9.0 para 5.8 mm, o máximo de rotação de 0.50° para 0.28°, e as câmaras do fim da cadeia são as que mais melhoram (na level_4, a 007 passa de 12.7 para 3.3 mm).
- **Que efeito têm os erros de registo na nuvem agregada?** A figura (b, c) mostra um corte vertical através do canto de uma caixa da level_4. Com as poses estimadas, a face lateral aparece **deslocada ~8 mm**, mas não mais espessa (1.1 mm de desvio padrão, como com as poses verdadeiras). Essa face é vista pelas câmaras 003–005, que são vizinhas, têm erros de 9–11 mm e erram todas para o mesmo lado. As faces vistas pelas câmaras perto da 000 quase não se mexem. O resultado é uma caixa com as faces nos sítios errados, que parece mais comprida ou mais curta: com as poses estimadas, o comprimento e a largura têm 4–10 mm de erro, contra <1 mm com as poses verdadeiras (Parte 3). Onde câmaras com erros diferentes veem a mesma superfície, ela fica duplicada. Isto vê-se em 3D com `./evaluate.py --scene <cena> --show_registration`. A segmentação dá outra medida do efeito (Parte 2): na level_4, com as poses estimadas, só 70% dos pontos de cada caixa ficam a menos de 5 mm da caixa verdadeira (98% com as poses verdadeiras).

## Parte 2: Segmentação

Código: `saviboxes/segmentation.py`. Parâmetros: `SegmentationParams`. Avaliação: `evaluation/segmentation_metrics.py`.

### Abordagem

0. **Região de interesse:** as câmaras estão à volta da mesa e a olhar para ela. O ponto mais próximo de todos os eixos óticos (mínimos quadrados) fica a ~2 cm do centro da mesa. Só se usam os pontos numa esfera de 1 m à volta desse ponto, o que tira logo o chão e as paredes. Segue-se o downsampling a 4 mm.
1. **Plano da mesa:** três planos por RANSAC (`segment_plane`), retirando os inliers de cada um antes do seguinte. De cada plano fica o maior grupo do DBSCAN. Entre os planos com pelo menos 30% dos pontos do maior, o tampo é o mais perto do ponto para onde as câmaras olham, e o plano é reajustado a esse grupo por SVD. A normal é orientada para o lado das câmaras, que estão acima da mesa.
2. **Referencial da mesa:** origem no centro do tampo, z = normal, x ao longo do lado maior do retângulo de área mínima dos pontos do tampo (`cv2.minAreaRect`). Nas cenas testadas, a origem fica a 0.1–4.5 mm do centro verdadeiro do tampo e o eixo z a ~0.01° da vertical.
3. **Recorte:** pontos entre 5 mm e 50 cm acima da mesa e dentro dos limites do tampo.
4. **Clustering euclidiano** (DBSCAN, `eps` = 1.5 cm). Os grupos com menos de 200 pontos são descartados.
5. **Cor (Nível 4):** se houver menos grupos do que caixas, o maior grupo é dividido em dois por k-means na **cromaticidade** (r, g) = (R, G)/(R+G+B), e repete-se. A divisão só é aceite se as duas cores médias estiverem a mais de 0.08 uma da outra. Caixas da mesma cor (Nível 3) ficam, por isso, num só grupo, e é o ajuste por otimização que as separa.

![Segmentação](docs/segmentacao.png)

Na level_4, as três caixas estão encostadas, e o clustering euclidiano dá um só grupo (a). A cromaticidade separa-as (b).

### Decisões

- **Porquê a cromaticidade e não o RGB?** O topo e os lados da mesma caixa têm iluminação diferente: o RGB muda, mas a proporção entre os canais quase não muda. Com o RGB, o k-means podia separar o topo dos lados em vez de separar as caixas.
- **Porquê dividir pela cor só quando faltam grupos?** O número de caixas é conhecido. Se o clustering euclidiano já dá esse número (Nível 2), não há nada a separar. E a divisão não é forçada: se as cores não forem diferentes, o grupo fica inteiro.
- **Porque não ficar com o maior plano?** Era o que fazíamos, e o teste de stress mostrou que falha. O chão está ~0.8 m abaixo do ponto para onde as câmaras olham e, com a esfera de 1 m, parte dele fica dentro da região de interesse. Quando as caixas tapam muito o tampo, o chão visível é maior do que o tampo. Numa cena com 4 caixas, o RANSAC escolheu o chão em 4 de 6 sementes, e a cena inteira dava IoU 0. Com vários planos e o critério "grande e perto do ponto para onde as câmaras olham", o tampo é escolhido em todas as sementes e em todas as cenas testadas. O chão está a ~0.8 m desse ponto e o tampo a poucos cm. Os topos das caixas também estão perto, mas são pequenos. O teste `test_table_is_found_even_when_the_floor_is_bigger` reproduz o caso.

### Resultados

| Cena | Conjuntos / caixas | Cor usada | Precisão (poses verdadeiras) | Recall (poses verdadeiras) | Precisão (poses estimadas) | Recall (poses estimadas) |
|---|---|---|---|---|---|---|
| level_1 | 1 / 1 | não | 0.99 | 0.96 | 0.73 | 0.96 |
| level_2 | 3 / 3 | não | – | – | 0.68 | 0.96 |
| level_4 | 3 / 3 | sim | 0.98 | 0.95 | 0.70 | 0.96 |
| level_4_no_noise | 3 / 3 | sim | 0.99 | 0.95 | 0.99 | 0.96 |

As tabelas de todas as cenas são geradas com `./analysis/segmentation_study.py --scenes_dir <pasta> [--poses result]` e ficam em `results/segmentation_study_*.md`.

- **O recall não chega a 1** por duas razões: os pontos a menos de 5 mm da mesa são cortados, e a margem de 5 mm da avaliação também conta como "da caixa" alguns pontos do tampo encostados a ela.
- **Com as poses estimadas e ruído, a precisão desce para ~0.7.** Não são pontos de outros objetos: as faces estão deslocadas alguns milímetros (Parte 1) e saem da margem de 5 mm da caixa verdadeira. Com uma margem de 10 mm a precisão volta a ~0.95 (level_4), e sem ruído é 0.99.
- **No Nível 3 há 1 conjunto para 2 caixas** (recall médio 0.49). É o esperado, porque as caixas da mesma cor encostadas só são separadas no ajuste.

## Parte 3: Ajuste das caixas

Código: `saviboxes/fitting.py` (otimização) e `saviboxes/baseline_bbox.py` (bounding box). Parâmetros: `FittingParams` e `BBoxParams`.

### Método base: bounding box

Para cada grupo: remoção estatística de outliers, `get_minimal_oriented_bounding_box()` e conversão para a convenção da caixa. O eixo da OBB mais alinhado com o z da mesa passa a ser a altura, e os outros dois dão o comprimento, a largura e o yaw. Para tratar o método de forma justa usamos a OBB **mínima**: a `get_oriented_bounding_box()` (por PCA) inclina-se e dá IoU de 0.45–0.68, contra 0.85–0.88 da mínima.

### Método principal: ajuste por otimização

- **Parâmetros**, por caixa e no referencial da mesa: `x, y, z, yaw, length, width, height`. As caixas que, na estimativa inicial, assentam na mesa ficam com `z = 0` fixo, porque a face de baixo nunca é vista e, com `z` livre, a caixa podia subir ou descer sem custo.
- **Resíduos** (`scipy.optimize.least_squares`, `loss="soft_l1"`, `f_scale` = 5 mm):
  1. um por ponto: a distância à **superfície visível** (topo e 4 lados, sem a base) da caixa que melhor o explica. A associação ponto → caixa é o `min` sobre as caixas, calculado **dentro** da função objetivo, por isso não há ciclo exterior;
  2. **sobreposição:** a profundidade de penetração entre cada par de caixas, pelo teorema do eixo separador;
  3. **topo com dados** (modelo → dados): as amostras no topo visível de cada caixa têm de ter pontos observados perto, porque as câmaras estão acima da mesa;
  4. **suporte:** a base de uma caixa empilhada tem de assentar no topo da caixa de baixo.
- **Estimativa inicial:**
  - com uma caixa no grupo, um retângulo robusto (percentis 1–99, e não os extremos) e a altura do topo pelo pico do histograma de z;
  - com várias caixas no grupo (Nível 3), geram-se centenas de divisões dos pontos: planos verticais de corte (a "junta" entre caixas) a vários ângulos e posições, e k-means em xy e em xyz. As divisões ordenam-se pelo custo **sem** otimizar, que é barato, e otimizam-se as melhores, com pelo menos uma de cada família;
  - para as pilhas há uma família própria, **"camadas"**. Os topos visíveis são os picos do histograma de z, mais o ponto mais alto do grupo. Os pontos entre dois topos consecutivos são o topo e os lados de uma só caixa, e o retângulo robusto dessa fatia dá a caixa, com a base no topo de baixo.
- **Escolha** entre os arranques otimizados:
  - descartam-se as soluções com uma caixa "fantasma" (topo sem pontos);
  - entre custos quase iguais (até 5% ou ~1 mm por ponto), prefere-se a solução sem caixas empilhadas;
  - entre custos empatados (1% ou ~0.3 mm por ponto), fica a mais equilibrada e com caixas menos alongadas.
- **Ajuste conjunto:** cada grupo é ajustado sozinho e depois todas as caixas são reajustadas em conjunto. Cada ponto só pode ser explicado pelas caixas do seu grupo, mas a sobreposição é penalizada entre todas.
- **Visualização da evolução:** a figura abaixo, ou em 3D com `./analysis/fitting_study.py --scenes_dir <pasta> --only <cena> --show`.

![Evolução do ajuste](docs/evolucao_ajuste.png)

Na figura de cima, a estimativa inicial vem de uma das divisões por planos de corte e tem a caixa da esquerda rodada ~15°. Em poucas iterações, a otimização roda-a, encolhe as duas caixas até às faces observadas e põe a junta no sítio. A distância mediana dos pontos ao modelo desce de ~7 mm para 0.9 mm, que é o nível do ruído. Os estados são guardados só quando o custo total desce. O custo inclui as penalizações, e por isso a mediana pode subir num estado intermédio.

### Resultados

![Bounding box vs otimização](docs/ajuste.png)

Vista de cima com as poses verdadeiras. Nas cenas resolúveis, as caixas da otimização (azul) coincidem com as verdadeiras (tracejado, por baixo do azul). A bounding box (laranja) envolve o grupo inteiro: no Nível 3 dá uma caixa só para duas ou três. Na `level_3_aligned` a junta verdadeira (tracejado) não tem nenhuma evidência nos dados (ver "casos impossíveis").

Erros médios por nível, com as cenas com e sem ruído. As tabelas por cena estão em `results/fitting_study_gt.md` e `results/fitting_study_result.md`.

**Com as poses verdadeiras** (isola a segmentação e o ajuste; `./analysis/fitting_study.py`):

| Nível | Método | IoU 3D | Posição (mm) | z (mm) | Yaw (°) | Length (mm) | Width (mm) | Height (mm) |
|---|---|---|---|---|---|---|---|---|
| 1 | bounding box | 0.91 | 4.0 | 5.8 | 0.04 | 5.0 | 5.0 | 3.7 |
| 1 | otimização | **1.00** | 0.1 | 0.2 | 0.01 | 0.3 | 0.2 | 0.1 |
| 2 | bounding box | 0.90 | 3.9 | 5.6 | 0.04 | 5.3 | 5.5 | 3.5 |
| 2 | otimização | **1.00** | 0.1 | 0.1 | 0.02 | 0.3 | 0.2 | 0.2 |
| 3 | bounding box | 0.22 | 218 | 33 | 6.3 | 76 | 66 | 26 |
| 3 | otimização | **0.94** | 9.0 | 0.2 | 0.01 | 17.6 | 0.3 | 0.2 |
| 4 | bounding box | 0.90 | 3.7 | 5.0 | 0.08 | 4.8 | 5.3 | 3.3 |
| 4 | otimização | **0.99** | 0.3 | 0.1 | 0.02 | 0.5 | 0.5 | 0.2 |

**Com as poses estimadas** (sistema completo; `--poses result`):

| Nível | Método | IoU 3D | Posição (mm) | z (mm) | Yaw (°) | Length (mm) | Width (mm) | Height (mm) |
|---|---|---|---|---|---|---|---|---|
| 1 | bounding box | 0.88 | 4.5 | 5.7 | 0.07 | 8.6 | 10.9 | 3.6 |
| 1 | otimização | **0.96** | 1.7 | 0.2 | 0.07 | 3.3 | 5.0 | 0.2 |
| 2 | bounding box | 0.86 | 4.8 | 5.8 | 0.11 | 9.9 | 10.8 | 3.4 |
| 2 | otimização | **0.96** | 1.9 | 0.2 | 0.09 | 4.4 | 4.4 | 0.3 |
| 3 | bounding box | 0.24 | 214 | 33 | 6.3 | 52 | 81 | 22 |
| 3 | otimização | **0.90** | 10.6 | 0.1 | 0.13 | 20.3 | 5.7 | 0.2 |
| 4 | bounding box | 0.85 | 5.0 | 4.9 | 0.08 | 11.5 | 9.6 | 3.1 |
| 4 | otimização | **0.94** | 2.8 | 0.2 | 0.07 | 4.4 | 5.3 | 0.2 |

No Nível 3, com as poses verdadeiras, todas as cenas resolúveis ficam entre 0.97 e 1.00: heights, widths, rotated, empilhadas e três caixas, com e sem ruído. A média desce por causa da `level_3_aligned` (0.63–0.66), que é impossível. Daí também os 17.6 mm de erro no comprimento.

### Problemas encontrados e como foram resolvidos

| Sintoma | Causa | Solução |
|---|---|---|
| Nível 4: larguras 15–30 mm a mais | a face partilhada com a caixa vizinha não tem pontos; ajustada sozinha, a caixa cresce por ela | ajuste conjunto + penalização de sobreposição |
| Caixas encostadas repeliam-se (Nível 4: IoU 0.76) | a penalização era a raiz cúbica do volume da interseção, que tem derivada infinita em 0 | profundidade de penetração (SAT): linear e nula para caixas que só se tocam |
| Caixa empilhada alargava-se por cima da de baixo (+9 cm) | a face de baixo da caixa de cima "explicava" os pontos do topo da de baixo | distância só às faces visíveis + resíduos de topo com dados |
| Caixa "fantasma" (fatia de 2 cm junto a uma face) | explicava os pontos mais afastados de uma face espessa por causa do ruído | `min_dimension` = 5 cm + rejeição de caixas com o topo sem pontos |
| Estimativas iniciais muito largas | o `cv2.minAreaRect` usa os pontos extremos | retângulo robusto (percentis) |
| Cenas sem ruído do Nível 3: escolhia a interpretação "empilhada" (IoU 0.42) | sem ruído os custos são quase zero e a tolerância de 5% (relativa) já não apanha empates | tolerâncias com uma parte absoluta ("diferença equivalente a X mm por ponto") |
| Pilha de 3 caixas (teste de stress): IoU 0.35 | nenhuma estimativa inicial tinha três caixas empilhadas: o k-means e as juntas põem sempre caixas lado a lado | família "camadas" (uma caixa por topo visível): 0.99 com as poses verdadeiras, 0.91 no sistema completo, sem mudar as outras cenas (±0.01) |
| 9 s por grupo, e sem convergir | 300 avaliações esgotadas (parâmetros em metros e radianos) e jacobiano a recalcular todas as caixas | `x_scale="jac"`, `ftol`/`xtol` = 1e-6, e jacobiano que só recalcula a caixa perturbada |

### A analisar

- **Uma caixa pode crescer sem que o erro aumente?** Sim, por qualquer face sem pontos:
  1. pela base, que assenta na mesa e nunca é vista. Por isso fixamos `z = 0` nas caixas assentes;
  2. pela face encostada a outra caixa, que nenhuma câmara vê. Por isso há o ajuste conjunto e a penalização de sobreposição;
  3. uma caixa empilhada pode alargar-se por cima do topo da de baixo. Por isso a distância só conta as faces visíveis e há os resíduos de topo.

  A regra geral é que os resíduos ponto → modelo só castigam o que tem pontos, e uma caixa que cresce para uma zona sem pontos não paga nada. É preciso um resíduo modelo → dados (o topo tem de ter pontos) ou restrições.
- **Duas caixas podem ocupar o mesmo espaço? O que acontece se isso for permitido?** Sem penalização, duas caixas podem explicar os mesmos pontos ou interpenetrar-se pela face que partilham. As dimensões ficam erradas (no Nível 4 as caixas cresciam 15–30 mm umas para dentro das outras), e uma caixa pode "engolir" a vizinha. A penalização tem de ser zero quando as caixas apenas se tocam, porque essa é a situação real dos Níveis 3 e 4.
- **Porque é que este ajuste dispensa um ciclo exterior?** A associação é um `min` dentro da função objetivo: em cada avaliação, cada ponto vai para a caixa que nesse momento o explica melhor. Para o otimizador, os resíduos são uma função só dos parâmetros (contínua, por troços). Um ciclo "associar, otimizar, associar, …" ficaria preso às associações erradas do início. Aqui, um ponto muda de caixa assim que outra o explica melhor.
- **Que pontos determinam cada parâmetro? Um ponto no meio do topo ajuda a estimar o comprimento?** Não: mudar o comprimento não mexe na distância desse ponto ao topo, que é a sua altura, por isso a derivada é zero. O topo fixa a altura. As faces laterais fixam o comprimento, a largura, a posição e o yaw. As bordas do topo e os resíduos de topo também ajudam a fixar a extensão.
- **Porque é que a bounding box é tão sensível ao ruído? Que pontos usa, afinal?** Só os extremos, isto é, o invólucro convexo. Um ponto que o ruído (ou um flying pixel) empurra para fora alarga logo a caixa. Daí os ~10 mm a mais no comprimento e na largura das cenas com ruído, e os ~5 mm de erro em z: a base da caixa fica no ponto mais baixo que sobreviveu ao recorte da mesa, que é feito a 5 mm. Sem ruído, a mesma bounding box dá 0.95–0.96 de IoU. O ajuste usa todos os pontos, com uma loss robusta, e fica abaixo de 1 mm.

### Nível 3: casos impossíveis

![Junta final vs junta inicial](docs/seam_scan.png)

`./analysis/seam_scan.py` começa o ajuste com a junta entre as duas caixas em várias posições e mede onde ela fica no fim:

- **Caixas iguais e perfeitamente alinhadas (`level_3_aligned`): impossível.** A junta fica onde começou (sobre a diagonal), de 5 a 45 cm, **sempre com o custo mínimo**. As caixas formam um paralelepípedo único, e a face entre elas não é vista. Não há informação para a localizar, nem sequer a direção do corte: sem ruído, dividir o bloco ao comprido (duas caixas de 0.5 × 0.1 m) explica os pontos tão bem como dividi-lo ao meio. Escolhemos a divisão mais equilibrada e com caixas menos alongadas, que minimiza o erro esperado (IoU ~0.65 nesta cena).
- **Alturas diferentes, mas alinhadas (`level_3_heights`): ambíguo.** A junta fica bem localizada (a <5 mm), mas a mesma superfície visível é explicada por "uma caixa baixa e comprida com outra em cima" com praticamente o mesmo custo (diferença < 1%). Escolhemos a interpretação sem empilhamento, por ser a mais simples.
- **Larguras diferentes, caixas rodadas, empilhadas desencontradas, três caixas:** resolúveis. A junta converge para a posição verdadeira, e o IoU fica entre 0.97 e 1.00.

### Nível 4: cor

Há três maneiras de usar a cor (`./analysis/color_study.py`):

- **(a)** separar os pontos pela cor na segmentação e aplicar a bounding box a cada conjunto;
- **(b)** separar os pontos pela cor e ajustar as caixas (é a que o pipeline usa);
- **(c)** não separar pela cor e pô-la na função objetivo (`fitting.use_color`). Cada caixa recebe uma das cores dominantes do grupo (k-means na cromaticidade, associação pelo algoritmo húngaro). O resíduo de cada ponto passa a ser √(d_geom² + (w · d_cor)²): **cada ponto escolhe a caixa que melhor explica a sua posição e a sua cor**.

**Como pesar os erros geométricos e os de cor (Parte 06, Ex. 3)?** Os dois entram no **mesmo** resíduo por ponto, combinados por soma de quadrados. Assim cada ponto conta uma vez, e nenhum dos termos é afogado pelo número de resíduos do outro. O peso w (m por unidade de cromaticidade) converte cor em distância. Com w = 0.2, o ruído de cor de um ponto (~0.01–0.03) vale 2–6 mm, a mesma ordem do ruído geométrico, e a diferença entre duas caixas de cores distintas (≥ 0.3) vale ≥ 6 cm. Com w entre 0.05 e 0.2 o resultado foi o mesmo (IoU 0.98–0.99 na `level_4_mixed`).

**Qual é a mais robusta quando alguns pontos têm a cor errada?** No teste, uma fração dos pontos à volta da mesa recebe a cor de outro ponto dessa zona (de outra caixa ou da mesa). A tabela dá o IoU 3D médio, com as poses verdadeiras, em `level_4`, `level_4_mixed`, `level_4_no_noise` e `level_4_mixed_no_noise`. A tabela por cena está em `results/color_study.md`.

| Cores erradas | (a) cor + bbox | (b) cor + ajuste | (c) cor na função objetivo |
|---|---|---|---|
| 0% | 0.90 | **0.99** | **0.99** |
| 5% | 0.73 | 0.81 | **0.89** |
| 10% | 0.74 | 0.81 | **0.97** |
| 20% | 0.72 | 0.70 | **0.90** |

- **(a) é a pior:** a bounding box alarga-se para conter cada ponto com a cor errada.
- **(b) decide "tudo ou nada" na segmentação.** Com 5% de cores erradas, o k-means de cores já separa mal as duas cenas mistas (IoU 0.63), e o ajuste não recupera. Com 20%, o mesmo acontece na `level_4` (0.50).
- **(c) decide ponto a ponto.** Um ponto com a cor errada mas no sítio certo continua perto da sua caixa, e a loss robusta limita o seu peso. É a mais robusta em média, mas não em todos os casos. Na `level_4_mixed_no_noise` com 5% caiu para 0.60, e com 10% e 20% voltou a 0.98. As cores dominantes de cada grupo vêm de um k-means, e quando uma delas sai errada a estimativa inicial também sai. Por isso, (c) depende mais da aleatoriedade do que (b).
- **Um detalhe que fez a diferença:** na estimativa inicial de (c) só contam os pontos de cor inequívoca. Sombras e fronteiras têm cores intermédias que alargavam as caixas iniciais (IoU 0.15–0.58 → 0.98–0.99 na `level_4_mixed`).

**Porque é que o pipeline continua a usar (b)?** Sem cores erradas, que é o caso das cenas do simulador, (b) e (c) dão o mesmo resultado (0.99). (c) é mais sensível à aleatoriedade e, num grupo de caixas da mesma cor (Nível 3), o k-means de cores inventaria cores "diferentes" a partir do ruído e da iluminação. Com dados reais, com mais cores erradas, (c) seria a escolha. Pode ser ligada com um ficheiro de parâmetros com `{"fitting": {"use_color": true}}`.

## Limitações conhecidas (teste de stress)

Para ver onde o sistema falha antes do dia da apresentação, gerámos 13 cenas fora do conjunto de desenvolvimento (`scene_configs/stress/`) e corremos o sistema completo como no dia (`--num_boxes_file`). Não houve nenhum crash, e todas as cenas tiveram um `result.json` válido, em 39–73 s.

| Cena | Caixas | IoU 3D | Câmaras (mm / °) | O que mostra |
|---|---|---|---|---|
| Nível 3, 4 caixas em grelha 2×2 | 4 | 0.94 | 3.2 / 0.12 | 4 caixas da mesma cor encostadas resolvem-se |
| Nível 3, 4 caixas em fila | 4 | 0.93 | 3.5 / 0.16 | idem |
| Pilha de 3 | 3 | 0.91 | 4.4 / 0.16 | resolvida com a família "camadas" (antes 0.35) |
| Ponte (uma caixa sobre duas) | 3 | 0.43 | 3.4 / 0.12 | os topos das caixas de baixo estão tapados. Com as poses verdadeiras dá 0.94, mas com as estimadas a escolha passa a "tudo na mesa". Caso no limite da informação disponível |
| Nível 4 com cores parecidas | 3 | 0.74 | 8.5 / 0.23 | a divisão por cor é rejeitada (diferença < `color_min_distance`) e a cena é tratada como Nível 3 |
| Caixas pequenas (4 cm, 3 cm de altura) | 3 | 0.66 | 2.1 / 0.08 | `min_dimension` = 5 cm obriga-as a crescer. Com 3 cm, estas sobem para 0.89, mas a ponte cai de 0.94 para ~0.40 (aparecem caixas finas), por isso ficou nos 5 cm |
| Caixa a sair 3 cm da borda | 2 | 0.90 | 6.4 / 0.11 | a parte de fora do tampo perde-se no recorte, com pouco efeito |
| 4 câmaras (90° entre elas) | 3 | 0.21 | 1310 / 90 | o registo falha: há pouca sobreposição entre câmaras vizinhas |
| 12 câmaras | 3 | 0.96 | 4.5 / 0.08 | mais câmaras, igual ou melhor |
| Exposure changes | 3 | 0.33 | 196 / 11.6 | o registo falha: o ICP colorido e o *score* assumem a mesma cor em todas as imagens. Seria preciso a correção fotométrica (extra) |
| Mesa 1.8 × 1.0 m, câmaras mais longe | 3 | 0.97 | 3.0 / 0.14 | a região de interesse de 1 m chega |
| Nível 2, 4 caixas rodadas | 4 | 0.84 | 8.0 / 0.22 | o ajuste está certo, mas o registo ficou a 8 mm e as caixas saem ~12 mm maiores (o limite do registo, Parte 1) |
| Caixa grande (50 × 30 × 40 cm) | 1 | 0.95 | 98 / 5.4 | um par errado foi aceite com *score* 0.197 (limiar 0.18) e a câmara 007 ficou a 0.75 m. O IoU quase não sofre, mas mostra que o limiar não é infalível |

O teste revelou também um erro que nunca tinha aparecido nas cenas de desenvolvimento: a segmentação podia escolher o chão em vez do tampo (Parte 2). Foi corrigido.

## Resultados no dia da apresentação

As 5 cenas do professor (`Trabalho1/cenas_dia_apresentacao`, sem ground truth) foram corridas com `./run_all_scenes.py --ask_num_boxes --output_dir results_dia --jobs 2`: 185 s no total, sem nenhuma falha de execução. Não havendo ground truth, a avaliação é visual. Em `results_dia/<cena>/imagens.png` as caixas estimadas estão projetadas em todas as fotografias, e se baterem certo em todas, o registo e o ajuste estão bons.

| Cena | O que se avaliava | Resultado | Porquê |
|---|---|---|---|
| cena_1 | registo sem anel (trajetória à mão, sem volta completa) | ❌ falhou | o par 003 ← 004 foi rejeitado (score 0.06: a câmara salta para o lado oposto da mesa) e o fecho 006 ← 000 também (0.10). As câmaras 004–006 ficaram sem ligação e foram deixadas na identidade |
| cena_2 | segmentação: mesa inclinada e de outro tamanho, caixa pequena junto à borda | ✅ bem | mesa detetada com 1.04 × 0.75 m, sem pressupor normal, altura nem dimensões. A caixa pequena (9 × 9 × 8 cm) não foi cortada nem descartada |
| cena_3 | ajuste fácil: cubo pequeno, caixa comprida e baixa, 10 imagens | ✅ bem | as 3 caixas batem certo nas 10 imagens (caixa comprida: 41 × 12 × 8 cm) |
| cena_4 | Nível 3: duas caixas lado a lado de alturas diferentes + uma empilhada | ⚠️ ambígua | a silhueta bate certo em todas as câmaras, mas a interpretação escolhida foi "caixa comprida e baixa com outra por cima" em vez de "duas lado a lado" |
| cena_5 | Nível 4: 4 cores, duas com a mesma altura encostadas, uma muito baixa, uma empilhada | ✅ bem | a cor separa as 4 caixas. A caixa baixa não desapareceu com a mesa (recorte a 5 mm), mas saiu com 5.0 cm de altura, o mínimo do ajuste: na realidade pode ser mais baixa |

![cena_1](results_dia/cena_1/imagens.png)

**cena_1, porque falhou.** O registo assume que imagens consecutivas se sobrepõem, como num anel à volta da mesa. Com o par 003 ← 004 rejeitado e sem fecho do ciclo, as câmaras 004–006 formaram um grupo separado e ficaram na identidade. O erro maior foi usar na mesma as suas nuvens. Os pontos "fantasma" juntaram duas caixas na segmentação (2 grupos para 3 caixas), e o ajuste dividiu esse grupo como se fosse o Nível 3, daí a caixa de 58 cm. Uma câmara mal registada contamina todas as etapas seguintes. A correção tem dois passos:

1. deixar de fora da nuvem agregada as câmaras que não foi possível registar. Perdem-se vistas, mas as caixas vistas pelas outras câmaras ficam certas;
2. registar cada câmara desligada contra **todas** as outras e ficar com o par de maior score, em vez de só contra a seguinte. É isto que torna o registo independente da trajetória.

Experimentámos as arestas a dois passos (`skip_one_edges`, já existente): não chegaram, porque os pares 002 ← 004 e 003 ← 005 também não ligaram os dois grupos de câmaras.

Esta cena também pergunta o que acontece nas faces que nenhuma câmara vê:

- **a bounding box** acaba no último ponto visto e fica mais pequena nessa direção;
- **o ajuste** não tem resíduos nessas faces, mas a extensão continua definida pelas bordas do topo, visto de cima, e pelos resíduos de topo, que obrigam o topo a ter pontos.

![cena_4](results_dia/cena_4/imagens.png)

**cena_4, porque é ambígua.** Duas caixas lado a lado com 10 e 20 cm de altura têm a mesma superfície visível que uma caixa comprida de 10 cm com outra de 10 cm por cima. É o caso "alturas diferentes alinhadas" do Nível 3. Nas nossas cenas resolvíamos o empate preferindo a solução com todas as caixas assentes, mas aqui há sempre uma caixa empilhada (a de cima), por isso essa regra não se aplica. A família "camadas", acrescentada para as pilhas depois do teste de stress, deu a interpretação empilhada com o menor custo. A correção natural é preferir a solução com **menos** caixas empilhadas, e não só "nenhuma empilhada". Não a aplicámos no dia: a cena não tem ground truth e, ao testá-la, a mesma cena deu interpretações diferentes de corrida para corrida, porque depende do RANSAC da segmentação.

## Dificuldades encontradas

- **Registo em cenas com muitos planos.** O ICP geométrico desliza ao longo do chão, das paredes e do tampo sem que o erro aumente, e o SIFT falha com 45° entre câmaras. Foi preciso o ICP colorido e um critério de escolha com cor (Parte 1).
- **Escolher entre candidatos.** O fitness do Open3D não distingue um alinhamento que deslizou do certo, e foi preciso inventar um *score* que também olhe para a cor.
- **Faces sem pontos.** A maior parte dos problemas do ajuste vem do facto de uma caixa poder crescer para onde não há dados: a base, as faces encostadas e o topo da caixa de baixo (Parte 3, "A analisar").
- **Ambiguidades do Nível 3.** Perceber que a `level_3_aligned` é impossível, e não um erro do código, exigiu o estudo da junta (`seam_scan.py`). Também foi preciso definir regras de desempate (preferir caixas assentes, equilibradas e pouco alongadas).
- **Cenas sem ruído.** Com custos quase nulos, as tolerâncias relativas deixam de funcionar, e passaram a ter uma parte absoluta.
- **Tempo de execução.** Houve cenas a demorar 75 s só no registo. A paragem antecipada dos candidatos, o jacobiano por caixa e o `x_scale="jac"` deixaram o registo em ~30 s (15 s sem ruído) e o ajuste em 1–40 s, conforme o nível.
- **Erros que só aparecem por acaso.** A escolha do chão em vez do tampo dependia da semente do RANSAC, e nas nossas cenas de desenvolvimento nunca aconteceu. Só um teste com cenas novas e várias sementes o mostrou.
- **Distância entre as poses verdadeiras e as estimadas.** O ajuste chega a 0.99–1.00 com as poses verdadeiras, mas os ~5 mm de erro das câmaras custam ~0.05 de IoU. É o principal limite do sistema. A otimização conjunta das câmaras e das caixas (extra do enunciado) seria o passo seguinte.

## Interpretações do enunciado

- **Avaliação da segmentação:** um ponto conta como "da caixa" se estiver dentro da caixa verdadeira alargada de 5 mm, para tolerar o ruído de profundidade.
- **Associação das caixas na avaliação:** usa-se o algoritmo húngaro sobre 1 − IoU, com uma pequena parcela de distância para desempatar caixas sem sobreposição. As caixas não associadas contam com IoU 0, como no dia da apresentação.
- **Simetrias:** consideram-se equivalentes as rotações de k·90° em torno de z, com a troca de `length` ↔ `width` nas rotações ímpares. Os erros são os da versão com menor erro de yaw.
- **Número de caixas no Nível 3:** é dado por `--num_boxes` e nunca se lê do `config.json`. Se a segmentação der mais grupos do que caixas, ficam os maiores; se der menos, o ajuste divide os grupos.

## Estrutura

```
main.py              interface do enunciado; escreve sempre um result.json válido
evaluate.py          avaliação de um result.json (o único ponto que lê o ground_truth.json)
run_all_scenes.py    corre o main.py em todas as cenas de uma pasta (subprocesso + timeout) e grava imagens
show_result.py       mostra um result.json já calculado (janela 3D, imagens.png, vista.png)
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
  visualization.py   visualizações 3D (Open3D)
evaluation/          AVALIAÇÃO
  ground_truth.py    leitura do ground_truth.json
  metrics.py         erros das câmaras, IoU 3D, simetrias, associação
  segmentation_metrics.py  precisão e recall da segmentação
  report.py          tabelas em Markdown
analysis/            estudos para as questões "A analisar" e figuras do README
scene_configs/       configurações das cenas extra (empilhadas, três caixas, Nível 4 misto) e do teste de stress
docs/                imagens do README
params/              conjuntos de parâmetros (ex.: rapido.json, para testes)
tests/               testes (avaliação, main, runner, registo, segmentação, ajuste, separação)
results/             result.json de cada cena e tabelas dos estudos
```

## Convenções

- `T_A_B` transforma pontos de B para A: `p_A = T_A_B · p_B`.
- Câmara: x para a direita, y para baixo, z para a frente. Todas as poses estão no referencial da `camera0` (imagem 000).
- Caixa: origem no centro, x ao longo de `length`, y ao longo de `width`, z ao longo de `height`, a apontar para cima.
- Na avaliação, as caixas passam para o referencial do mundo (origem no centro do tampo, z para cima), com `T_world_box = T_world_camera0 · T_camera0_box`.
