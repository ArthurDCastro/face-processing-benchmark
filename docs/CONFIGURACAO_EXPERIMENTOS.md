# Especificação para o Codex — Configurações experimentais

Este documento orienta o **Codex a criar os arquivos de configuração** do repositório `face-processing-benchmark`. **Este documento não é um arquivo de configuração**: os arquivos YAML deverão ser gerados pelo Codex no repositório, respeitando os documentos científicos já aprovados.

## 1. Objetivo e fontes de verdade

Centralizar parâmetros de datasets, métodos e experimentos, evitando valores fixos no código e garantindo reprodutibilidade. Antes de criar arquivos, o Codex deve consultar, nesta ordem, os documentos que existirem no repositório:

1. `docs/PROTOCOLO_EXPERIMENTAL.md`: cenários, condições, volume e resultados esperados.
2. `docs/METRICAS_AVALIACAO.md`: definições, fórmulas e interpretação das métricas.
3. `docs/METODOS_SELECIONADOS.md`: lista final e adaptações de comparabilidade.
4. `docs/DATASETS_SELECIONADOS.md` e `docs/DOWNLOAD_DATASETS.md`: finalidade e organização dos datasets.
5. `docs/ESTRUTURA_REPOSITORIO.md`: convenções da arquitetura.

Se algum documento estiver na raiz, utilizar seu caminho real. Em caso de divergência, **não inventar um valor**; registrar a incompatibilidade e manter a configuração pendente.

## 2. Arquivos a serem criados pelo Codex

```text
configs/
├── common.yaml
├── datasets.yaml
├── methods.yaml
└── experiments/
    ├── e1_centering.yaml
    ├── e2_background_removal.yaml
    └── e3_preprocessing_effect.yaml
```

| Arquivo                        | Responsabilidade                                                                                                                      |
| ------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------- |
| `common.yaml`                  | Semente, hardware/dispositivo configurável, logging, repetições, saída de resultados e políticas compartilhadas                       |
| `datasets.yaml`                | Cadastro de LFW, PPM-100 e P3M-500-NP, caminhos relativos, manifestos, finalidade e quantidade esperada                               |
| `methods.yaml`                 | Cadastro dos oito métodos principais e do refinamento complementar, com IDs, implementação, checkpoint e parâmetros                                  |
| `e1_centering.yaml`            | Centralização facial na LFW: quatro detectores, cenários e critérios de avaliação                                                     |
| `e2_background_removal.yaml`   | Remoção de fundo em imagens **originais**: quatro métodos de base e duas configurações refinadas, com PPM-100 e P3M-500-NP                        |
| `e3_preprocessing_effect.yaml` | Comparação pareada entre C0 (original), C1 (centralizada com padding) e C2 (centralizada por recorte), usando as seis configurações de segmentação |

Não gerar arquivos duplicados para parâmetros que já estejam definidos em `common.yaml` ou `methods.yaml`. Cada experimento deve referenciar métodos e datasets por seus IDs, não copiar suas configurações.

## 3. Conteúdo obrigatório

### 3.1 Configurações comuns

- Semente aleatória inicial: `42`, explicitamente declarada.
- Caminhos de datasets, checkpoints e saídas **relativos à raiz do repositório**, não ao diretório corrente do terminal; não utilizar caminhos locais absolutos ou exemplos como `/caminho/datasets`.
- Diretório de saída por experimento e execução (`run_id`), com metadados da configuração efetiva.
- Registro de falhas por imagem, sem omissões silenciosas.
- Execução em CPU/GPU configurável, sem presumir que haja GPU.
- Cinco repetições de medição de desempenho após aquecimento, conforme protocolo; registrar também tempos individuais e custo das etapas auxiliares.
- Arquivos de resultados por amostra em formato estruturado (CSV/JSON), conforme protocolo.

### 3.2 Datasets

- `lfw`: 1.000 imagens inicialmente, para E1; posicionamento sintético e referência facial **aproximada**.
- `ppm100`: 100 imagens com máscaras, para testes técnicos e validação de E2 e E3.
- `p3m500np`: 500 imagens com máscaras, reservadas para **avaliação final** de E2 e E3.
- Usar a estrutura realmente criada por `prepare_datasets.py` e `validate_datasets.py`, inclusive os manifestos em `processed/`; não mover nem modificar `raw/`.
- O Codex deve conferir os nomes reais das pastas/colunas do manifesto antes de fixar caminhos ou chaves YAML.

### 3.3 Métodos

Cadastrar exatamente os oito métodos principais:

| Objetivo                  | Métodos                      |
| ------------------------- | ---------------------------- |
| Centralização — clássicos | Viola-Jones; HOG + SVM       |
| Centralização — IA        | YuNet; SCRFD                 |
| Remoção — clássicos       | GrabCut; Minimum Barrier Saliency (MBS) |
| Remoção — IA              | MODNet; BiRefNet Portrait    |

- Diferenciar IDs estáveis, nomes de apresentação, tipo, implementação e parâmetros.
- Caminho/versão de checkpoint deve ser explicitamente configurável para métodos com pesos.
- Cadastrar MBS como `mbs`, com estado planejado até a implementação. Registrar variante, parâmetros e regra de conversão do mapa de saliência em máscara binária após validação técnica.
- O ID `closed_form_matting` identifica o refinador. Seus parâmetros numéricos ficam em `configs/methods.yaml`. A integração dos clássicos é controlada por `classical_refinement` em `configs/experiments/e2_background_removal.yaml`. Com `enabled: false`, o comparativo executa apenas os métodos de base.
- Não criar checkpoints fictícios nem declarar um método como implementado só por existir no cadastro.
- Registrar a semântica da saída (binária, máscara contínua, alfa) e qualquer conversão necessária para avaliação.

#### Refinamento clássico na comparação de desenvolvimento do E2

A trimap é gerada nas coordenadas originais, com a máscara inicial como
única entrada. A estratégia `ellipse` ou `rectangle` define a forma de ambos
os elementos estruturantes. Os lados dos kernels devem ser ímpares e
positivos. O parâmetro `unknown_band_radius_px` acrescenta esse número de
pixels ao raio de cada kernel. Com lados 3 e raio adicional 4, os dois lados
efetivos são de 11 pixels.

A morfologia replica os pixels da borda. O interior erodido recebe 1, a
região exterior à dilatação recebe 0 e a faixa intermediária recebe 0,5.
Máscaras vazias ou preenchidas produzem alfa uniforme e recebem o estado
`skipped_uniform`. Para máscaras mistas, a perda de qualquer rótulo é
registrada como falha na geração da trimap. A perda de rótulo após o
redimensionamento interno é registrada como falha no refinamento.

O script registra as proporções dos rótulos e conserva a máscara inicial,
a trimap, o alfa original em `float32` e os recortes transparentes. As
referências são carregadas após a geração das predições. A largura da faixa
e os demais parâmetros são pontos de partida para desenvolvimento. A
qualidade do refinamento e sua sensibilidade à máscara inicial permanecem
em avaliação.

O Boundary F1 usa a política comum de 0,2% da diagonal original, com
limites de 2 e 10 pixels. O comparativo clássico independente registra
o pico cumulativo de RSS de cada worker nas fronteiras das etapas.


#### MODNet na comparação de desenvolvimento do E2

O adaptador usa a arquitetura original em PyTorch, com um único
carregamento por execução. O checkpoint oficial é um dicionário de tensores.
O carregador usa `weights_only=True`, remove o prefixo `module.` dos pesos
do demo e valida as chaves e dimensões com carregamento estrito. A versão
do PyTorch e o SHA-256 efetivo são registrados no resumo.

O YAML do MODNet usa a política do demo como padrão. Normaliza RGB com média
e desvio de 0,5 por canal. Se os dois lados estão abaixo da referência de 512
pixels ou ambos estão acima dela, ajusta o lado curto à referência mantendo
a proporção. Arredonda os lados para baixo a múltiplos de 32, com mínimo
de 32 para proporções extremas. A estratégia opcional `long_side` ajusta
o lado longo à referência. A entrada e a restauração do alfa usam
interpolação por área. O alfa contínuo é usado para SAD, MSE e MAE.
IoU, Dice e Boundary F1 usam o mesmo limiar e a mesma tolerância
da comparação clássica no PPM-100.

O tempo de carregamento é separado de pré-processamento, inferência e
pós-processamento. Em CUDA, o adaptador sincroniza o dispositivo entre
etapas. A RAM reportada é o pico acumulado do processo (Linux e macOS).
Em CUDA, cada imagem também registra o pico de memória alocada pelo PyTorch,
incluindo o modelo residente. A validação experimental permanece pendente.

#### BiRefNet Portrait na comparação de desenvolvimento do E2

O adaptador usa 1024 × 1024 como resolução padrão, com redimensionamento
bilinear para o tamanho configurado e normalização RGB do demo oficial.
Em inferência, converte o último mapa de logits com uma única sigmoide e
restaura a resolução original por interpolação bilinear em ponto flutuante.
O benchmark usa o mapa de probabilidade de primeiro plano como alfa
operacional do recorte, com essa semântica indicada em `per_image.csv`.
SAD, MSE e MAE medem a diferença numérica para a referência contínua.
IoU, Dice e Boundary F1 seguem a binarização e a política de tolerância
usadas para MODNet. A validação experimental permanece pendente.

### 3.4 E1 — Centralização facial

- Usar LFW e quatro detectores.
- Cenários: deslocamento; rotação (0°, ±15°, ±30°); escala (70%, 100%, 130%); condições combinadas.
- Imagens sintéticas de 500 × 500 pixels, posição-alvo no centro e semente fixa.
- Critério histórico de acerto: até 15 px; também registrar erro normalizado.
- Priorizar métricas **após a centralização**, não somente a qualidade da caixa detectada.
- Registrar detecção ausente, recorte inválido, erro, dimensões e área preservada.
- A amostra usa ordenação canônica dos candidatos e embaralhamento com
  semente 42. O sorteio geométrico usa uma sequência por ID de origem.
  Cada imagem tem 11 linhas de cenário, com uma condição combinada sorteada.
- `prepare_e1_samples.py` reaproveita o relatório de integridade da LFW,
  exclui entradas inválidas e verifica os caminhos selecionados. Conserva
  os hashes do manifesto original, do relatório e da configuração. Se as
  imagens da LFW mudarem, regenere o relatório antes de preparar a amostra.
- O CSV tem identificadores da amostra e da entrada geométrica, caminho
  relativo ao diretório de datasets, dimensões de origem, cenário, variante,
  ângulo, escala, deslocamento, seis coeficientes da matriz e referência
  transformada. O JSON associado guarda a semente, as dimensões da tela,
  as contagens, a política de renderização e exclusões encontradas.
- A matriz 2 × 3 mapeia origem para tela, com rotação positiva anti-horária,
  escala isotrópica e pivô no centro de origem `(largura/2, altura/2)`. Essa
  coordenada também é a aproximação da posição facial no LFW alinhado.
  A referência é a aplicação da mesma matriz ao pivô e depende do
  alinhamento do acervo. Seu erro pode incluir deslocamento anatômico real
  em relação ao centro da fotografia.
- O executor futuro pode usar `render_variant` para aplicar a matriz
  registrada em uma única reamostragem bilinear, sobre fundo preto. O
  `input_id` permite reutilizar a mesma imagem renderizada entre métodos
  e entre cenários coincidentes. A preparação grava somente metadados.

### 3.5 E2 — Remoção de fundo

- Executar os quatro segmentadores de base sobre **imagens originais**. Declarar seis configurações com IDs estáveis. Usar `grabcut`, `mbs`, `modnet` e `birefnet_portrait` para as saídas próprias e `grabcut_closed_form_matting` e `mbs_closed_form_matting` para os pipelines refinados.
- Cada configuração refinada referencia o ID do método de base e `closed_form_matting`. A mesma máscara inicial deve alimentar o braço refinado e o braço de base. Para MODNet e BiRefNet Portrait, usar somente as respectivas saídas próprias.
- Chavear os resultados individuais por imagem, método de base e configuração. Incluir o identificador compartilhado da máscara inicial, caminhos dos artefatos, proporções da trimap e etapa de falha. Prever relatório pareado com deltas de qualidade e custo, número de pares válidos e cobertura. Registrar `base_ms`, `trimap_ms`, `refinement_ms`, latência total e pico de memória por configuração.
- Separar modo de testes (`ppm100`) e avaliação final (`p3m500np`); nunca ajustar parâmetros usando resultados finais.
- Registrar IoU, Dice, Boundary F1 e, quando aplicável, SAD/MSE e métricas complementares definidas no documento de métricas.
- Máscaras normalizadas em [0,1] e limiar de binarização inicial de 0,5.
- Registrar resolução original, resolução interna do modelo, redimensionamento, tempo, memória e falhas.

#### Executor numérico do E2-S1

`scripts/run_e2.py` resolve os IDs em `configurations` no YAML do E2. Cada
ID pode ser selecionado com `--configuration`. Sem esse argumento, são
usadas todas as configurações habilitadas. O modo técnico usa o manifesto
existente das 20 amostras PPM-100. O modo final seleciona o manifesto
P3M-500-NP com a política definitiva de Boundary F1. O CLI exige `--limit`, `--image-id` ou `--all` para
explicitar o conjunto a processar.

O executor percorre as mesmas imagens em sequência para cada método de
base. Em cada grupo clássico, decodifica a imagem uma vez, reutiliza a
predição de base no refinamento e carrega a referência uma vez, depois
das predições. Essa ordem mantém somente um segmentador de base residente
por vez. Cada grupo reabre os pares do manifesto para evitar manter as
imagens e referências de todo o conjunto na RAM. As máscaras 0/1 são
avaliadas como alfa binário; as máscaras contínuas mantêm a precisão
original. A avaliação recebe RGB e um carregador de alfa já alinhado,
permitindo que uma futura integração forneça pares transformados de C1 e C2.

A execução grava `config.json`, `per_image.csv`, `paired_deltas.csv` e
`summary.json`. Registra parâmetros, hashes, checkpoint, semântica,
geometria, tempos e falhas. As máscaras, trimaps e imagens permanecem em
memória. O carregamento dos modelos e do refinador fica no resumo. O
tempo por imagem exclui leitura dos arquivos e cálculo de métricas. A RAM
é o pico acumulado do processo e pode refletir imagens e métodos anteriores.
Em CUDA, é registrado o pico por bloco da memória alocada pelo PyTorch.
O E2-S2 registra as repetições em `timing_repeats.csv` e executa o
aquecimento antes das medições. A preparação final continua pendente.

#### Preparação final e retomada do E2

O E2-S1 calcula qualidade a partir do alfa registrado nas coordenadas
originais. O E2-S2 executa as mesmas configurações sem ler referências
nem calcular métricas. Carrega um segmentador por vez, reutiliza o RGB em
todas as repetições de um método para a imagem e usa a mesma máscara
clássica nos dois braços de cada repetição. O carregamento é registrado
em separado. Pré-processamento, inferência, pós-processamento, trimap e
refinamento são registrados quando aplicáveis. O `total_ms` refinado soma
base, trimap e refinamento. Decodificação, métricas, logs e escrita ficam
fora dos tempos. O S2 final usa dois aquecimentos por modelo e bloco,
cinco repetições por imagem e uma thread de CPU. A mediana é principal;
o resumo inclui média e desvio-padrão amostral.

A execução E2-S2 com as seis configurações é feita em CPU. Uma execução
CUDA separada pode selecionar MODNet e BiRefNet Portrait com
`--device cuda` e exige CUDA funcional. O controle de threads do executor
configura OpenCV e PyTorch. Para limitar outras bibliotecas, fixe antes
de iniciar o processo as variáveis de threads de BLAS, OpenMP e Numba e
mantenha-as constantes.

Os executores configuram uma thread em OpenCV e PyTorch e iniciam
bibliotecas nativas com limites por variáveis de ambiente. O suporte
efetivo de outras bibliotecas depende do backend. O pico de RSS é o
high-water mark cumulativo do processo, incluindo pesos e entradas.
Para comparar RAM isolada entre métodos, use um processo novo para cada
método nas mesmas condições. O pico CUDA mede bytes alocados pelo
PyTorch ao longo do bloco, incluindo pesos residentes. Os pontos após
carregar e após processar o bloco ficam no resumo. As antigas colunas
de memória por imagem são mantidas vazias para compatibilidade.

O diário `progress.sqlite3` confirma atomicamente cada grupo por método,
imagem e repetição. Para retomar, passe `--resume DIRETÓRIO` com as mesmas
opções científicas e seleção. Grupos já confirmados, inclusive falhas
registradas, são preservados. Um grupo interrompido antes da confirmação
é refeito. Os modelos ainda necessários são carregados e aquecidos
novamente. O executor verifica manifesto, parâmetros e software e, ao
recarregar um método parcialmente concluído, confere dispositivo e
checkpoint. O CSV é exportado do diário ao finalizar ou ao receber
Ctrl+C. Se o processo for encerrado abruptamente, retome pelo diário.
Execuções antigas sem diário permanecem como evidência técnica.

**Alternativas de trimap em desenvolvimento**

O raio adicional de desenvolvimento é 4 px. A rotina de seleção
compara 4, 8 e 12 px no manifesto completo do PPM-100. Cada método gera
uma máscara inicial por imagem e a reutiliza para os três raios.

```bash
python scripts/select_trimap_radius.py
```

O diretório `results/trimap_selection/run-*/` contém o CSV individual,
as falhas, o log e `selection.json`. Cada método usa a interseção das
fotos com IoU válido nos três raios. O escore conjunto dá peso igual
aos dois métodos. No empate, usar o Boundary F1 médio conjunto calculado
nas fotos com os três valores de contorno definidos. Persistindo empate,
ou se esse critério estiver indisponível, usar o menor raio. O empate
numérico admite diferença absoluta de até `1e-12`, com tolerância
relativa zero. Se faltar IoU comum para um método, a seleção é inviável.
O raio escolhido é aplicado manualmente no YAML do E2.

#### E2-S3 — Qualidade e desempenho na mesma rodada

O orquestrador usa E2-S3 por padrão. O executor mantém em memória a
predição de uma única inferência medida após o aquecimento. Lê a
referência e calcula as métricas de qualidade depois dessa medição.
Use E2-S2 para coletar múltiplas medições por imagem.
Uma falha de avaliação aparece no CSV de qualidade; os tempos medidos
continuam no CSV de desempenho. O diário confirma os registros de todas
as repetições e a qualidade da mesma imagem e método juntos.

`per_image.csv` e `paired_quality_deltas.csv` guardam qualidade.
`timing_repeats.csv` e `paired_deltas.csv` guardam desempenho.
O S3 usa os mesmos parâmetros e dispositivo para qualidade e desempenho.
Os cenários S1 e S2 continuam disponíveis para rodadas independentes.

```bash
python scripts/run_e2.py --scenario E2-S3 --limit 1
```

### 3.6 E3 — Influência da centralização e do recorte

- Dataset final P3M-500-NP com as seis configurações do E2 e três condições. A comparação C0/C1/C2 mantém a configuração de segmentação fixa.
  - **C0:** original.
  - **C1:** centralização com preenchimento.
  - **C2:** centralização por recorte.
- Usar **YuNet fixo no E3 final**, por decisão metodológica anterior à execução. A seleção explícita por CLI continua disponível em desenvolvimento.
- Aplicar à referência as transformações geométricas correspondentes às imagens, preservando o controle de pixels originais versus artificiais.
- Comparar as mesmas regiões originais correspondentes em C0/C1/C2 e registrar também métricas na saída inteira como análise secundária.
- Comparar qualidade, tempo da segmentação, tempo do pipeline e memória.
- Prever até 9.000 linhas, com 6.000 segmentações de base e 3.000 refinamentos antes de reutilização de C0 e falhas.

#### Executor numérico do E3

O executor compartilha o manifesto e os métodos do E2-S1. Um processo
prepara RGBs temporários em uma janela de até dez fotos. O processo
principal aplica todos os segmentadores sequencialmente na foto atual.
O diário conserva a primeira detecção, as matrizes e os limites válidos
por imagem. `--resume` exige as mesmas opções e o mesmo manifesto.

C1 reaplica a matriz de Padding ao alfa contínuo com interpolação
bilinear. A análise de saída inteira atribui alfa zero à área artificial.
C2 usa os mesmos limites inteiros do recorte RGB. Na análise controlada,
as predições voltam à grade da origem. A interseção de C0, C1 e C2 exige
suporte bilinear integralmente válido para C1. Os contornos são extraídos
no retângulo comum. Os CSVs separam `*_full` de `*_common`; os deltas
usam apenas `*_common`.

Sem detecção, C1 e C2 recebem linhas de falha. A inviabilidade geométrica
é registrada por condição. C0 continua elegível para a avaliação na
imagem inteira. Sem região comum ou com falha em um dos lados, o par
fica indisponível e permanece no CSV de diferenças. As falhas continuam
no denominador de cobertura. Os tempos registrados de detecção e
alinhamento são os da preparação geométrica e entram no custo estimado
de cada condição. O E3 faz uma única medição de segmentação por imagem e
configuração em C1 e C2. As métricas são calculadas depois, e a reprojeção
e os logs também ficam fora do tempo de segmentação. As repetições
cronometradas do E2-S3 pertencem ao E2.

Para reutilizar C0, gere E2-S1 ou E2-S3 com `--retain-c0-alpha`. A opção preserva
as predições originais em NPY e registra hashes da predição, da imagem e
da referência. O E3 verifica essas identidades, configurações, código,
checkpoints, definições de métricas e ambiente. Com `--e2-run`, uma
incompatibilidade é registrada e a execução encerra. Sem alfa verificável do E2, C0 e seus deltas pareados ficam indisponíveis. O E3 executa a inferência somente em C1 e C2. Mesmo quando a predição é reutilizada, a métrica na
região comum é recalculada. A execução padrão do E2 permanece numérica.

O YAML do E3 registra `selection_status: fixed` para YuNet. Um detector alternativo indicado por `--detector` é aceito somente em desenvolvimento.

## 4. Resultados e visualizações

Nos YAMLs, registrar **somente os identificadores** das tabelas e gráficos solicitados no `PROTOCOLO_EXPERIMENTAL.md`, sem implementar a geração nem criar dados. Preservar a nomenclatura `T1.1` a `T1.4`, `G1.1` a `G1.6`, `T2.1` a `T2.4`, `G2.1` a `G2.6`, `T3.1` a `T3.5` e `G3.1` a `G3.7`, conforme a descrição oficial de cada artefato.

A atualização descrita aqui é a especificação para a próxima revisão dos YAMLs executáveis. O histórico da avaliação independente do Closed-Form Matting está registrado em METODOS_SELECIONADOS.md.

## 5. Parâmetros ainda indefinidos

Não escolher arbitrariamente os seguintes valores: variante/checkpoint e hash de SCRFD, MODNet e BiRefNet; caminhos de modelos ausentes; inicialização de GrabCut; variante e regra de binarização do MBS; parâmetros da geração da trimap de refinamento; amostras exatas por cenário; método de intervalos de confiança; tamanho de lote/resolução interna específica de cada modelo.

Para valores que impeçam executar determinada tarefa, usar `null` (ou equivalente) **com comentário `TODO` explicativo** e prever validação clara no carregador. Não usar números fictícios ou valores silenciosos de fallback. É permitido criar campos e convenções, desde que documentados.

## 6. Regras de implementação

1. Produzir YAML válido, legível e comentado, com chaves e comentários em inglês; a documentação explicativa pode permanecer em português.
2. Usar nomes e IDs consistentes entre arquivos; evitar redefinições contraditórias.
3. Manter os arquivos versionáveis no Git, sem segredos ou diretórios pessoais.
4. Conferir a sintaxe de todos os YAMLs por parser e verificar referências cruzadas entre métodos/datasets/experimentos.
5. Quando houver carregador de configuração existente no projeto, respeitá-lo; caso não haja, **não implementar o pipeline científico nesta tarefa**. No máximo, adicionar uma verificação leve de esquema/referências ou documentar validações pendentes.
6. Não baixar datasets ou checkpoints, não executar modelos nem gerar resultados científicos nesta tarefa.
7. Não sobrescrever configurações existentes sem comparar as diferenças e preservar escolhas já confirmadas.

## 7. Critérios de aceite para o Codex

- [ ] Os seis YAMLs foram criados nos caminhos previstos.
- [ ] Os YAMLs refletem os três experimentos, os oito métodos principais e o Closed-Form Matting como refinamento complementar.
- [ ] Todos os datasets usam caminhos relativos compatíveis com o repositório.
- [ ] Nenhuma máscara de referência é utilizada como entrada para gerar a previsão.
- [ ] As configurações distinguem testes técnicos de avaliação final.
- [ ] Os parâmetros pendentes estão identificados e não receberam valores inventados.
- [ ] Os seis YAMLs são sintaticamente válidos e as referências cruzadas são coerentes.
- [ ] Nenhum algoritmo, dataset, checkpoint ou resultado foi criado artificialmente.


## Orquestração de E1, E2 e E3

`scripts/run_all.py` usa 20 imagens técnicas da LFW e 20 pares do PPM-100
em `test`. Em `ppm100` e `ppm500`, usa as 1.000 fontes LFW previstas pelo
E1. O E2 e o E3 usam respectivamente o manifesto completo de 100 pares
do PPM-100 ou o manifesto final de 500 pares do P3M-500-NP. As duas
seleções PPM-100 permanecem de desenvolvimento.

O E1 mede a distância da referência aproximada após Padding e Cropping.
A detecção é compartilhada entre as duas estratégias e entre linhas
com o mesmo `input_id`. O critério histórico de 15 px é restrito a saídas
de 500 × 500. A taxa normalizada usa 0,0212 sobre todas as amostras planejadas.
YuNet foi definido para o E3 final antes da execução, sem inferir um
resultado comparativo do E1.

O manifesto geral congela os insumos, as opções e a assinatura de ambiente.
A retomada reutiliza etapas completas verificando os hashes de seus
resultados e delega as etapas incompletas aos seus próprios diários.
Arquivos tabulares permanecem no diretório do executor. Para um E2-S1
externo, a auditoria exige metadados equivalentes da seleção, do estado
local dos arquivos de entrada, das configurações, da versão e dos
checkpoints. Versões antigas dos resultados podem carecer dessas
informações. Somente as predições retidas com proveniência verificável
podem ser reaproveitadas em C0 na região comum.

Em `ppm500`, o orquestrador seleciona S1 e S2 por padrão. S3 permanece
um atalho de uma medição por imagem para desenvolvimento. Os parâmetros
finais de desempenho estão fixados; a escolha do raio da trimap, a validação técnica e a revisão do protocolo
continuam pendentes.


### Comparações visuais

`scripts/generate_comparisons.py` usa as métricas registradas para selecionar
até `--n` linhas de cada extremo por configuração e condição, sem repetir
as linhas quando os extremos se sobrepõem. O padrão ordena por erro
normalizado de centralização no E1, IoU no E2 e IoU na região comum no E3.
Linhas sem a métrica ou com falha ficam fora do ranking. Use `--metric`
para escolher outra coluna, por exemplo `--metric iou_full` no E3, ou
`--path` para visualizar uma imagem específica.

- **E1:** foto LFW, entrada sintética e saída de Padding ou Cropping.
- **GrabCut, MODNet e BiRefNet:** entrada, alfa da predição, alfa de
  referência e recorte sobre fundo claro.
- **MBS:** os mesmos painéis e mapa de saliência quando recriado.
- **GrabCut e MBS refinados:** máscara inicial e trimap quando recriadas,
  além do alfa final, referência e recorte.
- **E3:** foto de origem com contorno da região comum, quando existente,
  entrada C1/C2 e os painéis de segmentação correspondentes.

O script reutiliza PNGs do E1 e alfas retidos do E2 quando disponíveis.
Quando faltarem, recria apenas as predições selecionadas e identifica a
recriação na prancha. O título mantém a métrica original registrada.
A geração visual do E3 trabalha somente em C1/C2. Por padrão a saída
vai para um novo diretório `comparisons-*/` dentro da execução. Sem
`--run-dir`, usa o `run_all` mais recente entre os três modos.


### Análise numérica e seleção de exemplos

```bash
python scripts/analyze_experiment.py e1 CAMINHO_E1 --group-by scenario_id rotation_deg
python scripts/analyze_experiment.py e2 CAMINHO_E2 --group-by refined --metric boundary_f1
python scripts/analyze_experiment.py e2 CAMINHO_E2_S2 --performance
python scripts/analyze_experiment.py e3 CAMINHO_E3
python scripts/generate_comparisons.py --run-dir CAMINHO_E3 --experiment e3 --selection CAMINHO_E3/analysis.json
```

Os agrupamentos base são detector e estratégia no E1, configuração no E2
e condição e configuração no E3. O E1 permite acrescentar `scenario_id`,
`offset_x`, `offset_y`, `rotation_deg` ou `scale`. O E2 aceita `method`
e `refined`. O E3 aceita `method` e `source_pixels_retained_ratio`.
A razão de área é usada conforme o valor registrado, sem intervalos
arbitrários. Para diferenças por área, a razão é a da condição
transformada e o C0 é o da mesma foto. `analysis.json` contém resumos, diferenças, exclusões,
falhas e exemplos com hash do CSV. Os exemplos incluem extremos,
proximidade à mediana e maiores deltas de ambos os sinais quando
existirem. O desempate usa `image_id` e, no E1, `sample_id`. O E3
seleciona diferenças C1−C0 e C2−C0 do IoU na região comum. As pranchas
geradas a partir da seleção ficam locais para revisão de integridade,
legibilidade e [direitos de reprodução](LICENSES_AND_ATTRIBUTIONS.md).

### Congelamento e execução final

1. Execute a seleção da trimap no PPM-100 e aplique o raio escolhido em
   `classical_refinement.trimap.unknown_band_radius_px` no YAML do E2.
2. Revise as configurações, execute os testes e confira os relatórios
   existentes de `validate_datasets.py`. Execute a validação técnica
   integrada na revisão e no ambiente que serão usados na avaliação final.
3. Confira a presença dos três experimentos, as seis configurações de
   segmentação, cobertura individual, os motivos de falha, os hashes
   dos checkpoints, o raio efetivo e o reaproveitamento de C0. O resumo
   técnico deve ter ao menos um par válido por método/configuração e
   condição comparada no E3.
4. Registre a aprovação e lance a avaliação final.

```bash
python -m pytest tests/test_protocol_pending.py tests/test_methodology.py tests/test_run_all.py tests/test_e2_integration.py tests/test_e3.py tests/test_generate_comparisons.py
python scripts/run_all.py --mode test
python scripts/validate_benchmark.py check CAMINHO_TEST
python scripts/validate_benchmark.py freeze CAMINHO_SWEEP/selection.json CAMINHO_TEST --tests-approved
python scripts/run_all.py --mode ppm500
python scripts/validate_benchmark.py check CAMINHO_PPM500
```

O congelamento registra a evidência em
`results/benchmark/protocol_freeze.json`. Cada execução integrada
escreve `run_manifest.json` com YAMLs efetivos, commit e hash do código,
ambiente, semente, datasets, conteúdo dos insumos, parâmetros,
checkpoints e metadados por etapa. Cada executor também registra um
manifesto com seu YAML e suas assinaturas efetivas. Campos indisponíveis ficam como
`null`. A retomada compara essas identidades e os hashes dos resultados
concluídos. Uma mudança relevante exige nova aprovação e outra execução.

No modo final, o E1 integrado opera sem exportar imagens. O E2-S1
retém alfa numérico para reaproveitamento em C0. O E2-S2 faz a medição
isolada em CPU conforme o YAML e o E3 usa YuNet. A auditoria confere
integridade dos arquivos, cobertura, identidades, valores indefinidos,
falhas e a origem de C0, sem refazer inferências. O campo
`scientifically_complete` distingue uma rodada final com cobertura
integral de uma rodada auditável com falhas ou comparações indisponíveis.

### Diagnóstico de desempenho do E3

**Evidência histórica.** Nos CSVs locais `run-gsbnf6xb` e
`run-pxuv35lb`, o tempo registrado do Padding foi de aproximadamente
79 s na mediana do primeiro caso e 90 s na imagem do segundo. Nessa
segunda imagem, a coluna de inferência registrou cerca de 0,55 s para
MODNet e 29,55 s para BiRefNet Portrait. O tempo de alinhamento da tabela
era o da primeira renderização. O código reexecutava a renderização nos
outros grupos de segmentação. Esses números mostram o custo observado e
a existência de trabalho repetido. A contribuição de cada biblioteca
para a saturação histórica de CPU e a atribuição do swap permanecem
indeterminadas.

Um processo dedicado prepara detecção, Padding e Cropping uma vez
por foto. C1 e C2 são gravados temporariamente em RGB sem perdas em
`prepared_rgb`. Depois do primeiro preenchimento de até dez fotos, o
processo principal roda todas as configurações da primeira foto e
continua consumindo enquanto houver fotos prontas. Se a fila esvaziar,
ele espera apenas a próxima foto. MODNet e BiRefNet ficam carregados e
executam sequencialmente.

Ao concluir uma foto, o processo principal grava os resultados no
SQLite, remove seus temporários e envia uma solicitação ao processo
de preparação. Quando não há solicitação, a preparação bloqueia no
canal de comunicação sem espera ocupada. `--queue-size` aceita 1 a 10
fotos e usa 10 por padrão. O limite inclui a foto em processamento.
Os RGBs têm SHA-256 e os temporários ainda necessários permanecem
disponíveis para retomada. O original e a referência são
compartilhados pelas configurações da foto atual. C0 continua vindo
do E2. O E3 usa mais memória para manter os dois modelos residentes
e pode preparar outra foto enquanto um deles executa.

Os limites nativos são definidos antes de importar as bibliotecas no
executor. OpenCV, PyTorch e Numba também recebem limites pelas APIs.
O PyTorch usa uma thread inter-op quando o runtime aceita a mudança.
No SCRFD opcional, ONNX Runtime usa sessão sequencial com uma thread
intra-op e uma inter-op. Um baseline técnico E2-S3 com configuração
explícita de threads continua determinando a configuração intra-op
compatível no E3. Em um processo de inspeção sem modelos nem inferência,
OpenCV, PyTorch intra-op/inter-op e Numba reportaram uma thread, com
OpenBLAS e OpenMP carregados. O processo reportou uma thread e zero swap
próprio, apesar do alto uso de swap do sistema. Esse teste verifica os
limites iniciais. A contagem durante inferências reais requer profiling.
Em Linux, as amostras de `/proc` distinguem threads do PID, RSS atual
e swap próprio dos valores de swap do sistema. Threads existentes podem
estar ociosas.

O Cropping usa uma fatia de pixels sem redimensionar. As dimensões
cabem na fonte, a caixa facial precisa caber no recorte e a razão da
fonte é preservada exatamente. Em seis fotos com erro de razão no CSV
histórico de transformações, largura e altura eram coprimas. Nessa
situação, o menor retângulo inteiro da mesma razão já é a própria foto.
Se a posição da face exigir um recorte menor, o alinhador registra a
inviabilidade. Uma caixa fora da foto e uma caixa que não cabe no
recorte centrado têm diagnósticos próprios. A política e essas falhas
foram preservadas.

O MODNet usa a regra oficial com referência de 512 e dimensões múltiplas
de 32. Ele pode ampliar uma entrada pequena quando o lado maior é menor
que a referência. O BiRefNet Portrait redimensiona cada entrada para
1024 × 1024 com a configuração atual, inclusive após Cropping. As
dimensões externas e internas no CSV permitem distinguir área recortada
de carga real da rede. Alterar resolução, resize, desfoque ou tolerar
razão aproximada no recorte exige avaliação metodológica separada.

Na execução histórica `run-20261130T165932Z-fdbehceo`, o E2-S3 tinha
`retain_c0_alpha: false`, e o E3 registrou `e2_baseline_unavailable`.
Para rodadas pareadas, passe `--require-c0 --e2-run CAMINHO_E2`.
O E3 verifica seleção, configurações e presença dos alfas antes do
processamento e mantém as verificações de hash e conteúdo no consumo.
Falhas registradas no E2 são sinalizadas antes da execução. C0 nunca
é inferido no E3.

#### Comparação reduzida

Rode os dois comandos na mesma máquina, com a mesma revisão, ambiente,
dispositivo, configurações e seleção. Use novos diretórios por rodada.
A primeira execução mede o caminho anterior, que renderiza para
cada modelo. A segunda usa a preparação compartilhada padrão. Inverta a ordem
nas repetições para reduzir efeitos de aquecimento e do cache do sistema.

```bash
python scripts/run_e3.py --mode technical_validation --limit 1 --profile \
  --configuration grabcut --configuration mbs --padding-cache-mib 0 \
  --run-dir /tmp/e3-por-modelo

python scripts/run_e3.py --mode technical_validation --limit 1 --profile \
  --configuration grabcut --configuration mbs \
  --run-dir /tmp/e3-preparado
```

Os comandos acima isolam C1/C2. Para medir C0, use o mesmo baseline
compatível em ambos. O `profile.csv` registra leitura, detecção, render
inicial e replay, transformação de referência, métricas completas e
comuns, verificação de C0, tempo real por condição, escrita no diário e
amostras de RSS, swap e threads. Cruze com `per_image_condition.csv`
por imagem e método para verificar dimensões, pixels, tempos do
segmentador por condição/configuração e resultados numéricos.
`profile_summary.json` registra a exportação e os runtimes observados.
Uma coluna de etapa ausente indica que ela não foi executada naquela
amostra. Os tempos de inferência dos adaptadores mantêm suas
sincronizações CUDA e excluem avaliação e escrita. O tempo científico
`alignment_ms` representa o custo da primeira renderização por foto.
Use as colunas do profiling para medir o trabalho efetivamente repetido.

A comparação mede o efeito da preparação compartilhada.
O `preparation_profile.csv` registra o custo dessa fase por foto. Para comparar a
mudança completa, execute também a revisão anterior com os mesmos
insumos e parâmetros, comparando tempo total, RSS, threads e métricas.
As novas medições não são diretamente equivalentes aos registros
históricos feitos em outra sessão. Para retomar uma rodada com profiling,
repita as opções de profiling e tamanho da fila. O diário rejeita combinações
incompatíveis de versões e opções.
