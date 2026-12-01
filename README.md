# Face Processing Benchmark

Projeto de Visão Computacional da UFPR para avaliar centralização facial e remoção de fundo.

| Experimento | O que avalia |
| --- | --- |
| E1 | Centralização facial por Cropping na LFW |
| E2 | Qualidade e desempenho da remoção de fundo em fotos originais (C0) |
| E3 | Efeito de Cropping (C2) na remoção de fundo |

## Preparação

Use Python 3.11 ou superior. Na raiz do repositório, prepare o ambiente.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[all,modnet,birefnet]'
```

Com os [datasets](docs/DOWNLOAD_DATASETS.md) e [checkpoints](models/README.md) disponíveis, prepare os manifestos.

```bash
python scripts/prepare_datasets.py --index
python scripts/validate_datasets.py --dataset all
python scripts/create_test_samples.py
python scripts/prepare_e1_samples.py
```

### Compatibilidade CUDA

O suporte a CUDA do MODNet e do BiRefNet Portrait depende da GPU, do driver
NVIDIA, da versão de Python e do par PyTorch/TorchVision instalado. Escolha
o build para o hardware do servidor e valide no mesmo ambiente que vai
executar o benchmark.

```bash
python -m pip check
python scripts/check_gpu.py
python scripts/check_gpu.py --device cuda --model modnet --model birefnet_portrait
```

O diagnóstico testa operações reais em CUDA. O último comando também testa
uma imagem sintética por modelo com os pesos locais. Nos YAMLs dos modelos,
`cpu` seleciona CPU, `cuda` exige uma GPU funcional e `auto` pode escolher
CPU na verificação inicial, com o motivo registrado. Consulte o
[guia de instalação e diagnóstico CUDA](models/README.md#diagnóstico-cuda-em-servidores-linux).

## Executar

| Modo | E1 | E2 e E3 |
| --- | --- | --- |
| `test` | 20 fotos da LFW | 20 pares do PPM-100 |
| `ppm100` | 1.000 fotos da LFW | 100 pares do PPM-100 |
| `ppm500` | 1.000 fotos da LFW | 500 pares do P3M-500-NP |

```bash
python scripts/run_all.py --mode test
```

- **E2:** em desenvolvimento, o E2-S3 usa uma inferência medida por foto e configuração para avaliar qualidade e tempo. No E2-S1/S3, `--threads N` permite rodar até três métodos simultâneos entre GrabCut, MBS e MODNet. O GrabCut também processa até N fotos simultâneas. O BiRefNet só inicia após todos os demais métodos terminarem e processa uma foto por vez. No modo final, E2-S1 mede qualidade e E2-S2 mede desempenho em CPU com dois aquecimentos, cinco repetições e uma thread.
- **E3:** usa YuNet por padrão e prepara C2 uma vez por foto. Em desenvolvimento, `--threads N` permite rodar até quatro modelos simultaneamente na foto atual. A próxima foto só entra na segmentação após todos os modelos da atual terminarem. Em desenvolvimento, `--detector` permite selecionar outro detector.
- **C0 no E3:** a rodada integrada padrão em modo `test` retém os alfas do E2. Para rodar somente E3 com C0, passe `--experiments e3 --e2-run CAMINHO_DO_E2` e aponte para um E2-S1 ou E2-S3 compatível com alfas retidos.

No `run_all`, E1 e E2 começam juntos. O E3 aguarda a conclusão do E2
quando ele faz parte da rodada.

Use `--experiments e2 e3` para selecionar etapas e `--resume` para
retomar a execução incompleta mais recente do modo. Os resultados e logs
ficam em `results/benchmark/<modo>/run-*/`. O terminal mostra progresso,
tempos e um resumo por modelo. Use `NO_COLOR=1` para desativar as cores.

O modo `ppm500` exige a seleção do raio da trimap, a validação técnica e
o congelamento do protocolo. [Procedimento de avaliação final](docs/CONFIGURACAO_EXPERIMENTOS.md#congelamento-e-execução-final)

## Comparações visuais

```bash
python scripts/generate_comparisons.py --all-methods
python scripts/generate_comparisons.py --run-dir CAMINHO_DO_E2 --n 3 --method grabcut
python scripts/generate_comparisons.py --run-dir CAMINHO_DO_E3 --path foto.jpg --condition C2
```

`--all-methods` usa a execução integrada mais recente por padrão e
seleciona os extremos por método e condição. `--n` controla quantos
casos selecionar em cada extremo, e `--path` busca uma foto específica.
[Critérios e conteúdo das pranchas](docs/CONFIGURACAO_EXPERIMENTOS.md#comparações-visuais)

## Documentação

- [Protocolo experimental](docs/PROTOCOLO_EXPERIMENTAL.md) e [configuração dos executores](docs/CONFIGURACAO_EXPERIMENTOS.md)
- [Métodos](docs/METODOS_SELECIONADOS.md) e [métricas](docs/METRICAS_AVALIACAO.md)
- [Datasets](docs/DATASETS_SELECIONADOS.md) e [licenças](docs/LICENSES_AND_ATTRIBUTIONS.md)
- [Etapas do projeto](ETAPAS.md)

## Relatório científico de E1, E2 e E3

Na raiz do repositório, aponte o gerador para uma execução já exportada de
`run_all.py` ou para o diretório de uma etapa individual.

```bash
python -m pip install -e '.[analysis]'
python scripts/generate_scientific_results.py \
  --run-dir results/benchmark/ppm100/RUN_ID \
  --experiments e1 e2 e3 --examples 3
```

Para analisar apenas E3 e indicar um E2 de outra execução:

```bash
python scripts/generate_scientific_results.py \
  --run-dir caminho/para/e3 --experiments e3 \
  --e2-run caminho/para/e2-s3 --examples 3 --output analysis
```

O destino padrão é `RUN_DIR/analysis`. As tabelas ficam em `tables/`, os
gráficos vetoriais em PDF e suas versões PNG em `figures/` e as seleções e os
painéis disponíveis em `examples/`. `summary.json` registra fontes e SHA-256,
contagens, falhas, indisponibilidades, estatísticas pareadas e a recuperação
de C0.

Cada `eN_qualidade_desempenho` tem três painéis com eixo de tempo
logarítmico compartilhado. E1 mostra taxa de sucesso, erro em pixels e
erro normalizado por tempo médio por variante válida. E2 e E3 mostram
IoU, Dice e BF1 por tempo médio total por imagem. As linhas ligam as
versões com e sem CFM em E2 e as condições C0 e C2 em E3.

- **LaTeX.** Cada tabela é um documento independente. Compile a partir de
  `analysis/tables/` com `pdflatex e1.tex`, `pdflatex e2.tex` ou
  `pdflatex e3.tex`. Os documentos usam `fontenc`, `booktabs`, `multirow`,
  `makecell`, `graphicx` e `hyperref`. `--check-latex` usa pdfLaTeX ou
  Tectonic disponível no `PATH`. Para inserir os gráficos no LaTeX, use
  os PDFs vetoriais com `\includegraphics` do pacote `graphicx`. Edite o layout em `tables/eN.tex`. Nas próximas gerações, os valores
  e links são atualizados em `tables/data/eN.tex`. Os links relativos apontam
  para cópias verificadas dos CSVs em `tables/data/sources/`. Preserve o diretório
  `data/` junto do PDF ao distribuir a tabela.
- **Tempos.** Os totais somam os tempos disponíveis das entradas válidas. As
  médias usam as entradas válidas com tempo registrado. Em E1, cada foto
  conta uma vez na coluna de fotos, e cada variante sintética válida contribui
  com sua própria medição. A taxa de sucesso normalizado usa as variantes
  registradas quando o limiar está habilitado. E2 usa a visão de qualidade
  de E2-S1 ou E2-S3, com uma linha por imagem e configuração. Em E2-S3 essa
  visão contém a primeira repetição. E3 usa `pipeline_ms`, que inclui
  pré-processamento e segmentação. O gráfico de E3 usa escala logarítmica e
  identifica tempos do E2 medidos sob outro regime como referência, quando
  houver equivalência de configuração. O JSON também fornece tempos de inferência
  quando medidos e os denominadores de cada resumo.
- **C0 em E3.** O relatório verifica a identidade registrada dos dados,
  incluindo o manifesto e a assinatura de caminhos, tamanhos e datas dos
  arquivos de entrada, além dos metadados de imagem, configuração, parâmetros
  e checkpoint. Os tempos exigem compatibilidade adicional de ambiente e
  paralelismo. Métricas recuperadas do E2 entram no domínio completo. O
  gráfico pareado mostra em painéis separados a região comum e o domínio
  completo de cada condição, com IC de 95% por bootstrap de fotos. Cada painel
  usa somente pares válidos no respectivo domínio. Condições ausentes, como C1
  nas execuções que exportam apenas C0 e C2, aparecem como indisponíveis.
- **Exemplos.** Para cada método/configuração e condição, a seleção registra
  até `n` fotos em cada categoria. Usa erro normalizado para E1 e IoU no domínio
  completo para E2/E3. Uma foto pode aparecer em categorias diferentes.
  Depois da seleção, o gerador usa os alinhamentos e alfas gravados ou recria
  os que faltarem, executando apenas os detectores e segmentadores necessários
  para os exemplos selecionados. A recriação usa as dependências dos métodos e
  os checkpoints da execução. Além da montagem, E2 e E3 exportam a foto
  original, os alfas previsto e de referência em PNG de 16 bits e o cutout
  em PNG. E1 exporta a montagem e a foto original. Se um painel falhar, a
  seleção e o motivo ficam registrados em `summary.json`. Use `--recorded-only`
  para montar painéis sem inferência ou `--examples 0` para pular os exemplos.
- **Logs.** O gerador mostra progresso no terminal. Use `-v` para ver
  cada exemplo e os motivos das falhas.

Veja a [documentação do relatório científico](docs/RELATORIO_CIENTIFICO.md)
para a lista de figuras e os critérios de recuperação de C0.

Teste com CSVs sintéticos, sem executar os modelos:

```bash
python -m pytest -q tests/test_scientific_results.py tests/test_generate_comparisons.py
```
