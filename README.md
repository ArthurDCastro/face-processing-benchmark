# Face Processing Benchmark

Projeto da disciplina de Visão Computacional da UFPR. Compara métodos de
centralização facial e remoção de fundo em três experimentos.

| Experimento | Avaliação |
| --- | --- |
| E1 | Centralização facial com Padding e Cropping na LFW |
| E2 | Qualidade e desempenho da remoção de fundo em imagens originais |
| E3 | Efeito da centralização e do recorte na remoção de fundo |

## Preparação

Use Python 3.11 ou superior. Na raiz do repositório:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[all,modnet,birefnet]'
```

Baixe os [datasets](docs/DOWNLOAD_DATASETS.md) e os [checkpoints](models/README.md).
Com os dados disponíveis, prepare os manifestos:

```bash
python scripts/prepare_datasets.py --index
python scripts/validate_datasets.py --dataset all
python scripts/create_test_samples.py
python scripts/prepare_e1_samples.py
```

## Execução

| Modo | E1 | E2 e E3 |
| --- | --- | --- |
| `test` | 20 imagens técnicas da LFW | 20 pares técnicos do PPM-100 |
| `ppm100` | 1.000 imagens da LFW | 100 pares do PPM-100 |
| `ppm500` | 1.000 imagens da LFW | 500 pares do P3M-500-NP |

```bash
python scripts/run_all.py --mode test
```

Em desenvolvimento, o E2 roda por padrão no cenário combinado `E2-S3`. Uma única inferência
medida por imagem fornece o tempo e a máscara para qualidade. As
métricas são calculadas após a medição. Use `--e2-scenarios E2-S1 E2-S2` para separar as
rodadas. O modo técnico integrado retém o alfa de C0 para verificar seu reaproveitamento no E3.

O E3 final usa YuNet. Em desenvolvimento, o `run_all.py` também aceita
`--detector` para testar outro detector no E3.
A comparação dos quatro detectores no E1 segue o protocolo.

```bash
python scripts/run_all.py --mode test --experiments e3 --detector scrfd
```

A inferência de C0 pertence ao E2.
Use `--experiments e1 e2` para selecionar etapas ou `--resume` para retomar
a última execução incompleta do modo. Os resultados numéricos e logs ficam
em `results/benchmark/<modo>/run-*/`.

No terminal interativo, as linhas de atividade mostram o progresso do
modelo, como `[05/20]`. O rodapé em negrito mostra o progresso geral
e o tempo decorrido, como `[E2] [05/80] 00:01:42`. Conclusões ficam em
verde, avisos em amarelo e erros em vermelho. Use `NO_COLOR=1` para usar
o formato simples.

No `run_all`, o rodapé reúne o tempo total e o progresso de cada
experimento. Verde indica concluído, amarelo em execução e a cor padrão
em espera. O progresso do E2 soma os cenários selecionados. Ao concluir
cada modelo, o log mostra o tempo de processamento após o carregamento
e a média por imagem processada na sessão.

No fim de cada experimento, o terminal resume os tempos registrados e as
métricas médias por modelo e condição. A média de tempo dá o mesmo peso
a cada imagem, mesmo quando há repetições no E2-S2.

No modo `ppm500`, o E2 executa S1 e S2 separados por padrão. O S2 usa
dois aquecimentos, cinco repetições e uma thread de CPU. A avaliação
final fica disponível após selecionar o raio, validar a rodada técnica
e registrar o congelamento.
[Seleção, validação e execução final](docs/CONFIGURACAO_EXPERIMENTOS.md#congelamento-e-execução-final)

O executor independente do E1 exporta as imagens alinhadas em PNG por padrão. O modo final integrado usa apenas resultados numéricos. O CSV do E1
registra o caminho em `output_image`. Use `--no-export-images` no
executor `scripts/run_e1.py` para uma rodada apenas numérica. O E3 usa
YuNet como detector fixo e aplica o alinhamento às fotos do seu
próprio dataset.

## Documentação

- [Protocolo experimental](docs/PROTOCOLO_EXPERIMENTAL.md)
- [Métricas](docs/METRICAS_AVALIACAO.md)
- [Métodos](docs/METODOS_SELECIONADOS.md)
- [Datasets](docs/DATASETS_SELECIONADOS.md)
- [Etapas do projeto](ETAPAS.md)
- [Licenças e atribuições](docs/LICENSES_AND_ATTRIBUTIONS.md)

### Comparações visuais

Gere pranchas a partir dos resultados de uma execução:

```bash
python scripts/generate_comparisons.py --run-dir CAMINHO_DO_E2 --n 3 --method grabcut
python scripts/generate_comparisons.py --run-dir CAMINHO_DO_E3 --path foto.jpg --condition C2
python scripts/generate_comparisons.py --all-methods
```

O primeiro comando seleciona as melhores e piores linhas por configuração.
O segundo aceita o caminho, o nome ou o ID da imagem. Ao passar o diretório
principal do benchmark, use `--experiment e1`, `e2` ou `e3` para limitar a
geração a um deles. Sem `--run-dir`, o script usa o `run_all` mais recente.
Com `--all-methods`, o script gera por padrão o melhor e o pior resultado
válido de cada configuração e condição e organiza os PNGs em subpastas.
[Critérios e conteúdo das pranchas](docs/CONFIGURACAO_EXPERIMENTOS.md#comparações-visuais)
