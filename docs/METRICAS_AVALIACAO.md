# Métricas de avaliação

Este documento define as métricas dos três experimentos do projeto **face-processing-benchmark**. A avaliação é organizada pelos **resultados das tarefas**, e não pelos componentes internos dos algoritmos:

1. **Centralização facial:** posicionar corretamente o rosto na imagem.
2. **Remoção de fundo:** extrair a pessoa da imagem original.
3. **Influência da centralização e do recorte:** medir se o pré-processamento modifica a qualidade e o desempenho da remoção de fundo.

Os critérios, limiares e estratégias de agregação devem ser fixados **antes** de executar a avaliação final. Métricas de qualidade e de desempenho computacional serão apresentadas separadamente.

## Experimento 1 — Centralização facial

**Pergunta:** entre Viola-Jones, HOG + SVM, YuNet e SCRFD, qual produz a centralização facial mais correta e eficiente quando inserido no mesmo pipeline de transformação?

**Base:** LFW. O protocolo inicial reutiliza a construção de imagens sinteticamente descentralizadas, com deslocamento, escala e rotação controlados. A posição de referência é aproximada, porque o centro das imagens LFW alinhadas não equivale necessariamente ao centro anatômico preciso do rosto.

**Controle:** usar os mesmos exemplos, transformações e política de seleção de rosto para todos os detectores; isolar a contribuição do detector mantendo o algoritmo geométrico de centralização fixo em cada comparação.

### Métricas principais

| Métrica | Definição | Melhor resultado |
|---|---|---|
| Erro de centralização (px) | Distância entre a posição **de referência do rosto após a transformação** e a posição-alvo da saída | Menor |
| Erro de centralização normalizado | Erro em pixels dividido pela diagonal da imagem de saída | Menor |
| Taxa de centralização correta (%) | Percentual de entradas com saída válida e erro abaixo de um limiar predefinido | Maior |

Para o centro de referência transformado \((x_r,y_r)\) e a posição-alvo \((x_t,y_t)\):

\[
E_c = \sqrt{(x_r-x_t)^2+(y_r-y_t)^2}
\]

\[
E_n = \frac{E_c}{\sqrt{W_{out}^2+H_{out}^2}}
\]

\[
T_c = \frac{\#\{\text{entradas com saída válida e } E_n \leq \tau\}}{N_{total}}\times 100
\]

O critério principal usa \(\tau=0{,}0212\), calculado na diagonal da saída. É uma aproximação de 15 px na tela 500 × 500. Para **reproduzir os testes anteriores**, também será reportada separadamente a taxa com tolerância de **15 px em imagens 500 × 500**, sem confundir esse resultado com avaliações em outras resoluções.

**Atenção:** usar como referência o rosto transformado a partir da anotação/posição estimada na entrada, **não** o centro da detecção gerada pelo próprio modelo; isso evitaria erros artificiais iguais a zero.

### Métricas complementares

- **Taxa de detecção (%):** fração de entradas em que há uma face detectada; serve para explicar falhas, não para definir sozinha o melhor centralizador.
- **Taxa de saída válida (%):** fração de entradas que produzem imagem geometricamente válida, sem região vazia indevida ou dimensões inválidas.
- **Área original preservada (%):** fração da imagem original efetivamente mantida na saída, medida com mapeamento geométrico.
- **Área de preenchimento (%):** fração de pixels da saída sem correspondência com a imagem original; relevante para centralização com padding.
- **Escala relativa da face:** tamanho do rosto em relação à saída, para identificar enquadramentos não comparáveis.

Falhas de detecção, centralização ou recorte são **insucesso** nas taxas sobre todas as entradas. As distribuições dos erros podem ser apresentadas apenas para saídas válidas, desde que a quantidade de falhas seja informada explicitamente.

## Experimento 2 — Remoção de fundo em imagens originais

**Perguntas.** Qual é o desempenho de GrabCut, MBS, MODNet e BiRefNet Portrait? Quanto muda a qualidade e o custo de GrabCut e MBS quando o Closed-Form Matting refina suas respectivas máscaras?

**Bases:** PPM-100 para testes e validação da implementação; **P3M-500-NP para avaliação experimental final**. Nesta avaliação, as imagens são processadas no enquadramento original, **sem recorte ou centralização prévia**.

### Métricas principais de segmentação binária

| Métrica | Definição | Melhor resultado |
|---|---|---|
| IoU | Interseção sobre união das máscaras binárias | 1 |
| Dice | Duas vezes a interseção dividida pela soma das áreas | 1 |
| Boundary F1 | F1 de correspondência entre contornos com tolerância espacial definida | 1 |

\[
IoU = \frac{|P\cap G|}{|P\cup G|}, \qquad Dice = \frac{2|P\cap G|}{|P|+|G|}
\]

\(P\) é a máscara prevista binária e \(G\), a máscara de referência binária. Máscaras alfa serão binarizadas **com o mesmo limiar fixado previamente**, inclusive para métodos que produzem saídas contínuas. O Boundary F1 exige explicitar a tolerância (em pixels ou normalizada pela diagonal) e a regra de correspondência entre bordas.

A tolerância definitiva é `min(10, max(2, 0.002 * hypot(largura, altura)))`
em pixels, com dimensões da foto original. No E3, C0, C1 e C2 usam o mesmo
valor nas regiões completa e comum. O contorno interno e a correspondência
euclidiana por vizinho mais próximo nas duas direções seguem a definição
existente. A tolerância é a mesma para todas as configurações e independe
da largura da trimap.

### Métricas de alpha matting

| Métrica | Definição | Melhor resultado |
|---|---|---|
| SAD | Soma das diferenças absolutas de alfa | Menor |
| MSE | Média dos erros quadráticos de alfa | Menor |
| MAE | Média das diferenças absolutas de alfa | Menor |

Com alfa de referência \(\alpha_i\) e alfa previsto \(\hat\alpha_i\), normalizados em \([0,1]\):

\[
SAD=\sum_{i=1}^{N}|\alpha_i-\hat\alpha_i|, \qquad
MSE=\frac{1}{N}\sum_{i=1}^{N}(\alpha_i-\hat\alpha_i)^2, \qquad
MAE=\frac{SAD}{N}
\]

Como o **SAD cresce com a quantidade de pixels**, registrar também MAE e resolução.

**Semântica das saídas.** A máscara inicial do GrabCut e a máscara binarizada do MBS entram na comparação de segmentação. O mapa de saliência do MBS representa relevância visual. Para SAD, MSE e MAE dos clássicos antes do refinamento, identificar as máscaras 0/1 como aproximações de alfa. O Closed-Form Matting e o MODNet estimam alfa. O BiRefNet Portrait fornece probabilidade contínua de primeiro plano, usada como aproximação de alfa. As máscaras verdadeiras ficam reservadas à avaliação.

IoU, Dice e Boundary F1 são adimensionais em `[0, 1]`, com valores
maiores indicando melhor concordância. Duas máscaras binárias vazias
resultam em IoU e Dice iguais a 1. Se apenas uma estiver vazia, ambas as
métricas valem 0. Boundary F1 é indefinido se os dois contornos estiverem
vazios, e vale 0 se apenas um estiver vazio. Valores indefinidos aparecem
como célula vazia no CSV e `null` no JSON. SAD é a soma não escalada dos
erros de alfa em `[0, N]`, onde `N` é o número de pixels avaliados.
MSE e MAE são médias por pixel em `[0, 1]`. As três métricas de alfa
continuam definidas para máscaras vazias válidas.

Uma falha de execução registra imagem, configuração, etapa e motivo, sem
criar predição artificial ou imputar métricas. Se a região comum do E3
estiver vazia, o registro recebe `empty_common_region` e preserva a
avaliação possível da imagem completa.

### Efeito pareado do refinamento

Para cada imagem e método clássico, reutilizar a mesma máscara inicial para calcular as métricas antes do refinamento e para gerar a trimap que produz o alfa refinado. Usar a mesma referência, o mesmo domínio válido e o mesmo limiar de binarização. Reportar os deltas como valor após o refinamento menos valor inicial. Deltas positivos de IoU, Dice e Boundary F1 indicam melhora. Para SAD, MSE e MAE, deltas negativos indicam melhora.

Reportar a distribuição dos deltas por método, a proporção de pares com ganho ou perda e a cobertura sobre todas as imagens previstas. Distinguir falhas do método inicial, da trimap e do solver. Incluir exemplos de correção de contorno e de regiões inteiras omitidas na máscara inicial. Registrar para cada trimap as proporções de primeiro plano certo, fundo certo e desconhecido. A qualidade na região desconhecida pode ser reportada como diagnóstico complementar, com indicação de sua cobertura.

Medir a latência de ponta a ponta e o pico de memória por configuração. Separar o custo da máscara inicial, da trimap e do solver. O custo incremental de tempo é a diferença pareada entre a latência refinada e a inicial. Para memória, medir os picos de cada configuração durante sua execução completa.

## Experimento 3 — Remoção de fundo antes e depois da centralização

**Pergunta:** a centralização, com ou sem recorte, altera a qualidade e o custo da remoção de fundo em relação ao processamento da fotografia original?

**Base principal:** P3M-500-NP, com as mesmas imagens e as seis configurações do Experimento 2. Cada par mantém a mesma configuração de segmentação.

### Condições

| Código | Entrada fornecida ao segmentador |
|---|---|
| C0 | Original, sem centralização ou recorte |
| C1 | Centralizada por deslocamento, sem recorte, com preenchimento nas áreas expostas |
| C2 | Centralizada com recorte, sem preenchimento |

As transformações de C1 e C2 devem ter **parâmetros e origem documentados**. Usar a mesma transformação geométrica em cada método de segmentação; não adaptar a centralização individualmente para favorecer segmentadores. Se o detector não conseguir centralizar uma imagem, registrar a falha e aplicar o protocolo de exclusão previamente definido para a comparação pareada, reportando o número de amostras excluídas.

### Métricas

Reutilizar integralmente as métricas de qualidade do **Experimento 2** (IoU, Dice, Boundary F1, SAD, MSE e MAE, quando adequadas), mais as métricas de tempo e memória definidas abaixo.

O resultado central será a **diferença pareada por imagem e método**:

\[
\Delta M_{C1}=M(C1)-M(C0), \qquad \Delta M_{C2}=M(C2)-M(C0)
\]

Para IoU/Dice/Boundary F1, diferença positiva indica melhoria. Para SAD/MSE/MAE, diferença negativa indica melhoria.

Reportar:

- Média, mediana e dispersão das diferenças pareadas.
- Percentual de imagens que melhoraram, pioraram ou permaneceram praticamente iguais (tolerância declarada).
- Intervalos de confiança e, se apropriado, testes estatísticos pareados.
- Tempo e memória por condição, acompanhados das **dimensões de entrada** e da **área de pixels processados**.

### Controle contra conclusões enganosas

1. **Máscara de referência transformada:** aplicar à máscara alfa de referência exatamente a transformação geométrica da imagem correspondente, com interpolação e convenções registradas.
2. **Região comparável:** além do resultado na saída inteira, calcular uma análise controlada na **região original preservada comum às condições**, após reprojetar máscaras para coordenadas comparáveis, evitando que o recorte pareça melhorar só por remover áreas difíceis.
3. **Padding:** distinguir área de imagem original de área preenchida; avaliar o preenchimento separadamente ou excluir sua região das métricas controladas, segundo regra predefinida.
4. **Resolução:** relatar o número de pixels processados, pois a redução de tempo em C2 pode resultar simplesmente de uma imagem menor. Se houver redimensionamento obrigatório por modelo, registrar as dimensões efetivas da inferência.
5. **Seleção de amostras:** usar o mesmo subconjunto de imagens para diferenças pareadas e divulgar a cobertura de cada condição.

## Desempenho computacional — aplicável aos três experimentos

| Métrica | Medida | Observação |
|---|---|---|
| Tempo por imagem (ms) | Mediana, média e dispersão | Separar carregamento/inicialização de inferência e pós-processamento |
| Memória máxima (MB) | Pico de RAM durante execução | Registrar método e ferramenta de medição |
| VRAM máxima (MB), se houver GPU | Pico de memória de vídeo | Não confundir com RAM |
| Tempo do pipeline completo (ms) | Detecção + transformação + segmentação | Principalmente para o Experimento 3 |
| Tamanho do modelo (MB) | Espaço ocupado pelos pesos | Apenas para modelos com pesos |

Fixar hardware, versões, dispositivo (CPU/GPU), número de threads, resolução, aquecimento (*warm-up*) e quantidade de repetições. Sincronizar a GPU nas medições temporais. Os resultados de tempo devem ser apresentados **com e sem** o custo do pré-processamento quando esse custo afetar a interpretação.

## Resumo das métricas por experimento

| Experimento | Qualidade principal | Desempenho |
|---|---|---|
| **1 — Centralização** | Erro (px), erro normalizado, taxa de sucesso | Tempo, RAM |
| **2 — Remoção de fundo** | IoU, Dice, Boundary F1, SAD, MSE | Tempo, RAM/VRAM |
| **3 — Antes × depois** | Diferenças pareadas das métricas do Exp. 2; avaliação em região comum | Diferenças de tempo, RAM/VRAM, resolução |

## Decisões a fixar antes da avaliação final

- Limiar de centralização correta e seu critério normalizado.
- Limiar de binarização das máscaras alfa.

- Estratégia de preenchimento e parâmetros do recorte.
- Regras de inicialização do GrabCut, conversão do mapa de saliência do MBS e geração de trimaps morfológicas para o Closed-Form Matting.
- Política de falhas e denominadores das métricas.
- Resolução de entrada, tratamento de máscaras e configurações dos modelos.

- Estratégia de análise estatística e tratamento de múltiplas comparações.

Essas escolhas serão detalhadas na definição dos cenários experimentais e congeladas antes da execução com o P3M-500-NP.

## Estatística descritiva e intervalos de confiança

O script `scripts/analyze_experiment.py` calcula média, mediana, desvio
padrão amostral, quartis, mínimo, máximo e contagens de valores válidos,
indefinidos, indisponíveis e falhas. A média e o IC usam o mesmo peso por
linha válida. Um grupo com uma única observação não tem desvio padrão
amostral definido.

O IC de 95% da média do indicador principal e das diferenças pareadas
usa 2.000 reamostragens com reposição e semente 42, pelos percentis 2,5 e
97,5. Cada sorteio usa a mesma lista de fotos em todos os grupos e
comparações do experimento. Um sorteio sem linhas válidas para uma
estimativa não define uma média. O JSON registra a quantidade de
sorteios válidos para cada IC. A unidade de reamostragem é a foto original. No E1, todas as
transformações da mesma foto entram juntas. No E2, o pareamento une
configurações pelo identificador da foto. No E3, C1 e C2 são comparados
com C0 dentro da mesma configuração, na região comum e na imagem
completa quando disponíveis. Os deltas usam direita menos esquerda. O
indicador principal é o erro normalizado no E1, IoU no E2 e IoU na região
comum no E3. O plano usa estatística descritiva e intervalos, sem
testes formais de hipótese ou p-valores.
