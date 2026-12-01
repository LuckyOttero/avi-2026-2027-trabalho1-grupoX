# savi-2026-2027-trabalho1-grupoX

SAVIBoxes: estimação da pose e das dimensões de caixas sobre uma mesa, a partir de várias imagens RGB-D.

> README em construção. As secções da abordagem, dos resultados e das questões "A analisar" vão ser acrescentadas à medida que cada parte for implementada.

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
| `lambda_geometric` do ICP colorido = 0.968 (Open3D) | 5–12 mm por par com ruído | a cor está ~0.7 px desalinhada da profundidade e puxa a translação; com 0.99 o erro médio das câmaras desce (ex.: 11.4 → 7.7 mm na `level_4_mixed`); com 0.999 a geometria volta a deslizar |
| Aceitar pares com *score* ≥ 0.10 | um par errado (0.7 m) foi aceite com 0.13 | os pares certos têm 0.26–0.46 e os errados ≤ 0.14: limiar = 0.18 |
| Par rejeitado (`level_3_three`, 0 ← 1: FPFH e SIFT falham sempre) | a câmara 1 ficava ligada pelo caminho mais longo do anel, sem fecho de ciclo: 13.9 mm de erro médio | nova tentativa só com ICP, a partir da composição do resto do anel (0 → 7 → … → 1): 3.5 mm nesse par, 8.4 mm de média |
| (custo do ponto anterior) | com `lambda_geometric` = 0.99 a rotação das câmaras piora ligeiramente (ex.: 0.07° → 0.17° na `level_1`) | troca aceite: a translação melhora mais, e o IoU médio das cenas com ruído sobe (+0.01; +0.08 na `level_3_three`) |
| Arestas extra a dois passos (0-2, 1-3, …) no grafo | +60% de tempo, erro igual ou ligeiramente pior | desligadas (`skip_one_edges`), ficam como opção |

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

## Parte 3: Ajuste das caixas

Código: `saviboxes/fitting.py` (otimização) e `saviboxes/baseline_bbox.py` (bounding box). Parâmetros: `FittingParams` e `BBoxParams`.

### Método base: bounding box

Para cada grupo: remoção estatística de outliers, `get_minimal_oriented_bounding_box()` e conversão para a convenção da caixa. O eixo da OBB mais alinhado com o z da mesa passa a ser a altura, e os outros dois dão o comprimento, a largura e o yaw. Para tratar o método de forma justa usamos a OBB **mínima**: a `get_oriented_bounding_box()` (por PCA) inclina-se e dá IoU de 0.45–0.68, contra 0.85–0.88 da mínima.

### Método principal: ajuste por otimização

- **Parâmetros**, por caixa e no referencial da mesa: `x, y, z, yaw, length, width, height`. As caixas que na estimativa inicial assentam na mesa ficam com `z = 0` fixo, porque a face de baixo nunca é vista e, com `z` livre, a caixa podia subir ou descer sem custo.
- **Resíduos** (`scipy.optimize.least_squares`, `loss="soft_l1"`, `f_scale` = 5 mm):
  1. um por ponto: a distância à **superfície visível** (topo e 4 lados, sem a base) da caixa que melhor o explica. A associação ponto → caixa é o `min` sobre as caixas, calculado **dentro** da função objetivo, por isso não há ciclo exterior;
  2. **sobreposição**: a profundidade de penetração entre cada par de caixas, pelo teorema do eixo separador;
  3. **topo com dados** (modelo → dados): amostras no topo visível de cada caixa têm de ter pontos observados perto, porque as câmaras estão acima da mesa;
  4. **suporte**: a base de uma caixa empilhada tem de assentar no topo da caixa de baixo.
- **Estimativa inicial:** com uma caixa no grupo, um retângulo robusto (percentis 1–99, e não os extremos) e a altura do topo pelo pico do histograma de z. Com várias caixas no grupo (Nível 3), geram-se centenas de divisões dos pontos: planos verticais de corte (a "junta" entre caixas) a vários ângulos e posições, e k-means em xy e em xyz. Ordenam-se pelo custo **sem** otimizar, que é barato, e otimizam-se as melhores, com pelo menos uma de cada família.
- **Escolha** entre os arranques otimizados: descartam-se as soluções com uma caixa "fantasma" (topo sem pontos); entre custos quase iguais (até 5% ou ~1 mm por ponto), prefere-se a solução sem caixas empilhadas; entre custos empatados (1% ou ~0.3 mm por ponto), a mais equilibrada e com caixas menos alongadas.
- **Ajuste conjunto:** cada grupo é ajustado sozinho e depois todas as caixas são reajustadas em conjunto. Cada ponto só pode ser explicado pelas caixas do seu grupo, mas a sobreposição é penalizada entre todas.
- **Visualização** da evolução: `./analysis/fitting_study.py --scenes_dir <pasta> --only <cena> --show`.

### Resultados (poses verdadeiras, para isolar o ajuste; `./analysis/fitting_study.py`)

| Nível | Método | IoU 3D | Posição (mm) | z (mm) | Yaw (°) | Length (mm) | Width (mm) | Height (mm) |
|---|---|---|---|---|---|---|---|---|
| 1 | bounding box | 0.87 | 4.6 | 4.9 | 0.08 | 10.1 | 10.0 | 0.7 |
| 1 | otimização | **1.00** | 0.1 | 0.1 | 0.01 | 0.5 | 0.3 | 0.1 |
| 2 | bounding box | 0.84 | 4.8 | 4.9 | 0.07 | 10.6 | 10.9 | 0.7 |
| 2 | otimização | **0.99** | 0.2 | 0.1 | 0.03 | 0.6 | 0.4 | 0.2 |
| 3 | bounding box | 0.23 | 215 | 33 | 6.3 | 96 | 37 | 22 |
| 3 | otimização | **0.93** | 8.7 | 0.1 | 0.04 | 17 | 0.5 | 0.2 |
| 4 | bounding box | 0.88 | 4.1 | 4.9 | 0.10 | 6.3 | 7.0 | 2.7 |
| 4 | otimização | **0.99** | 0.4 | 0.2 | 0.05 | 0.7 | 0.6 | 0.2 |

No Nível 3, todas as cenas resolúveis ficam entre 0.98 e 1.00 (heights, widths, rotated, empilhadas, três caixas). A média desce por causa da `level_3_aligned`, que é impossível (ver abaixo). As tabelas por cena e com as poses estimadas (sistema completo) estão em `results/fitting_study_gt.md` e `results/fitting_study_result.md`.

### Problemas encontrados e como foram resolvidos

| Sintoma | Causa | Solução |
|---|---|---|
| Nível 4: larguras 15–30 mm a mais | a face partilhada com a caixa vizinha não tem pontos; ajustada sozinha, a caixa cresce por ela | ajuste conjunto + penalização de sobreposição |
| Caixas encostadas repeliam-se (Nível 4: IoU 0.76) | a penalização era a raiz cúbica do volume da interseção, que tem derivada infinita em 0 | profundidade de penetração (SAT): linear e nula para caixas que só se tocam |
| Caixa empilhada alargava-se por cima da de baixo (+9 cm) | a face de baixo da caixa de cima "explicava" os pontos do topo da de baixo | distância só às faces visíveis + resíduos de topo com dados |
| Caixa "fantasma" (fatia de 2 cm junto a uma face) | explicava os pontos mais afastados de uma face espessa por causa do ruído | `min_dimension` = 5 cm + rejeição de caixas com o topo sem pontos |
| Estimativas iniciais muito largas | o `cv2.minAreaRect` usa os pontos extremos | retângulo robusto (percentis) |
| Cenas sem ruído do Nível 3: escolhia a interpretação "empilhada" (IoU 0.42) | sem ruído os custos são quase zero e a tolerância de 5% (relativa) já não apanha empates | tolerâncias com uma parte absoluta ("diferença equivalente a X mm por ponto") |
| 9 s por grupo, e sem convergir | 300 avaliações esgotadas (parâmetros em metros e radianos) e jacobiano a recalcular todas as caixas | `x_scale="jac"`, `ftol`/`xtol` = 1e-6, e jacobiano que só recalcula a caixa perturbada |

### A analisar

- **Uma caixa pode crescer sem que o erro aumente?** Sim, por qualquer face sem pontos: (1) pela base, que assenta na mesa e nunca é vista, e por isso fixamos `z = 0` nas caixas assentes; (2) pela face encostada a outra caixa, que nenhuma câmara vê, e por isso há o ajuste conjunto e a penalização de sobreposição; (3) uma caixa empilhada pode alargar-se por cima do topo da de baixo, e por isso a distância só conta as faces visíveis e há os resíduos de topo. A regra geral: os resíduos ponto → modelo só castigam o que tem pontos, e uma caixa que cresce para uma zona sem pontos não paga nada. É preciso um resíduo modelo → dados (o topo tem de ter pontos) ou restrições.
- **Duas caixas podem ocupar o mesmo espaço? O que acontece se isso for permitido?** Sem penalização, duas caixas podem explicar os mesmos pontos ou interpenetrar-se pela face que partilham. As dimensões ficam erradas (no Nível 4 as caixas cresciam 15–30 mm umas para dentro das outras), e uma caixa pode "engolir" a vizinha. A penalização tem de ser zero quando as caixas apenas se tocam, porque essa é a situação real do Nível 3 e do Nível 4.
- **Porque é que este ajuste dispensa um ciclo exterior?** A associação é um `min` dentro da função objetivo: em cada avaliação, cada ponto vai para a caixa que agora o explica melhor. Para o otimizador, os resíduos são uma função só dos parâmetros (contínua, por troços). Um ciclo "associar, otimizar, associar, …" ficaria preso às associações erradas do início; aqui, um ponto muda de caixa assim que outra o explica melhor.
- **Que pontos determinam cada parâmetro? Um ponto no meio do topo ajuda a estimar o comprimento?** Não: mudar o comprimento não mexe na distância desse ponto ao topo, que é a sua altura, por isso a derivada é zero. O topo fixa a altura. As faces laterais fixam o comprimento, a largura, a posição e o yaw. As bordas do topo (e os resíduos de topo) também ajudam a fixar a extensão.
- **Porque é que a bounding box é tão sensível ao ruído? Que pontos usa, afinal?** Só os extremos, isto é, o invólucro convexo: um ponto que o ruído (ou um flying pixel) empurra para fora alarga logo a caixa. Daí os ~10 mm a mais em cada dimensão e os ~5 mm de erro em z (a base da caixa fica no ponto mais baixo que sobreviveu ao recorte da mesa). Sem ruído, a mesma bounding box dá 0.96 de IoU. O ajuste usa todos os pontos, com uma loss robusta, e fica abaixo de 1 mm.

### Nível 3: casos impossíveis

![Junta final vs junta inicial](docs/seam_scan.png)

`./analysis/seam_scan.py` começa o ajuste com a junta entre as duas caixas em várias posições e mede onde ela fica no fim:

- **Caixas iguais e perfeitamente alinhadas (`level_3_aligned`): impossível.** A junta fica onde começou (sobre a diagonal), de 5 a 45 cm, **sempre com o custo mínimo**. As caixas formam um paralelepípedo único e a face entre elas não é vista. Não há informação para a localizar, nem sequer a direção do corte: sem ruído, dividir o bloco ao comprido (duas caixas de 0.5 × 0.1 m) explica os pontos tão bem como dividi-lo ao meio. Escolhemos a divisão mais equilibrada e com caixas menos alongadas, que minimiza o erro esperado (IoU ~0.65 nesta cena).
- **Alturas diferentes, mas alinhadas (`level_3_heights`): ambíguo.** A junta fica bem localizada (a <5 mm), mas a mesma superfície visível é explicada por "uma caixa baixa e comprida com outra em cima" com praticamente o mesmo custo (diferença < 1%). Escolhemos a interpretação sem empilhamento, por ser a mais simples.
- **Larguras diferentes, caixas rodadas, empilhadas desencontradas, três caixas:** resolúveis. A junta converge para a posição verdadeira, e o IoU fica entre 0.98 e 1.00.

### Nível 4: cor

Três maneiras de usar a cor (`./analysis/color_study.py`):

- **(a)** separar os pontos pela cor na segmentação e aplicar a bounding box a cada conjunto;
- **(b)** separar os pontos pela cor e ajustar as caixas (o pipeline usa esta);
- **(c)** não separar pela cor e pôr a cor na função objetivo (`fitting.use_color`). Cada caixa recebe uma das cores dominantes do grupo (k-means na cromaticidade, associação pelo algoritmo húngaro). O resíduo de cada ponto passa a ser √(d_geom² + (w · d_cor)²): **cada ponto escolhe a caixa que melhor explica a sua posição e a sua cor**.

**Como pesar os erros geométricos e os de cor (Parte 06, Ex. 3)?** Os dois entram no **mesmo** resíduo por ponto, combinados por soma de quadrados. Assim cada ponto conta uma vez e nenhum dos termos é afogado pelo número de resíduos do outro. O peso w (m por unidade de cromaticidade) converte cor em distância. Com w = 0.2, o ruído de cor de um ponto (~0.01–0.03) vale 2–6 mm, a mesma ordem do ruído geométrico, e a diferença entre duas caixas de cores distintas (≥ 0.3) vale ≥ 6 cm. Com w entre 0.05 e 0.2 o resultado foi o mesmo (IoU 0.98–0.99 na `level_4_mixed`).

**Qual é a mais robusta quando alguns pontos têm a cor errada?** Uma fração dos pontos à volta da mesa recebe a cor de outro ponto dessa zona (de outra caixa ou da mesa). IoU 3D médio, com as poses verdadeiras (`level_4`, `level_4_mixed`, `level_4_no_noise`):

| Cores erradas | (a) cor + bbox | (b) cor + ajuste | (c) cor na função objetivo |
|---|---|---|---|
| 0% | 0.88 | **0.99** | **0.99** |
| 5% | 0.79 | 0.87 | **0.99** |
| 10% | 0.79 | 0.87 | **0.90** |
| 20% | 0.75 | 0.80 | **0.81** |

- (a) é a pior: a bounding box alarga-se para conter cada ponto mal colorido.
- (b) toma uma decisão "tudo ou nada" na segmentação. Basta 5% de cores erradas para o k-means de cores separar mal a cena mista (IoU 0.63), e o ajuste já não recupera.
- (c) decide ponto a ponto: um ponto com a cor errada mas no sítio certo continua perto da sua caixa, e a loss robusta limita o seu peso. É a mais robusta.
- Um detalhe que fez a diferença: na estimativa inicial de (c) só contam os pontos de cor inequívoca. Sombras e fronteiras têm cores intermédias que alargavam as caixas iniciais (IoU 0.15–0.58 → 0.98–0.99 na `level_4_mixed`).

**Porque é que o pipeline continua a usar (b)?** Sem cores erradas, (b) e (c) dão o mesmo resultado nas cenas do simulador. (c) foi menos testada, é mais sensível à aleatoriedade da segmentação, e num grupo de caixas da mesma cor (Nível 3) o k-means de cores inventaria cores "diferentes" a partir do ruído e da iluminação. Com dados reais, com mais cores erradas, (c) seria a escolha.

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
scene_configs/       configurações das cenas extra (empilhadas, três caixas, Nível 4 misto)
docs/                imagens do README
params/              conjuntos de parâmetros (ex.: rapido.json, para testes)
tests/               testes (avaliação, main, runner, registo, separação estimação/avaliação)
results/             result.json de cada cena
```

## Convenções

- `T_A_B` transforma pontos de B para A: `p_A = T_A_B · p_B`.
- Câmara: x para a direita, y para baixo, z para a frente. Todas as poses estão no referencial da `camera0` (imagem 000).
- Caixa: origem no centro, x ao longo de `length`, y ao longo de `width`, z ao longo de `height`, a apontar para cima.
- Na avaliação, as caixas passam para o referencial do mundo (origem no centro do tampo, z para cima), com `T_world_box = T_world_camera0 · T_camera0_box`.
