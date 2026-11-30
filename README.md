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

Por padrão, o E2 roda no cenário combinado `E2-S3`. A primeira repetição
medida fornece a máscara para qualidade, e as métricas são calculadas
depois das medições. Use `--e2-scenarios E2-S1 E2-S2` para separar as
rodadas ou `--retain-c0-alpha` para disponibilizar as máscaras ao E3.

O E3 usa YuNet por padrão. O `run_all.py` encaminha `--detector` ao E3.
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

Antes de usar `ppm500`, registre o detector escolhido no E1 e fixe a
tolerância do Boundary F1, o aquecimento e o número de threads.
[Configuração e retomada](docs/CONFIGURACAO_EXPERIMENTOS.md)

O E1 exporta as imagens alinhadas em PNG por padrão. O CSV do E1
registra o caminho em `output_image`. Use `--no-export-images` no
executor `scripts/run_e1.py` para uma rodada apenas numérica. O E3 usa
o detector escolhido no E1 e aplica o alinhamento às fotos do seu
próprio dataset.

## Documentação

- [Protocolo experimental](docs/PROTOCOLO_EXPERIMENTAL.md)
- [Métricas](docs/METRICAS_AVALIACAO.md)
- [Métodos](docs/METODOS_SELECIONADOS.md)
- [Datasets](docs/DATASETS_SELECIONADOS.md)
- [Etapas do projeto](ETAPAS.md)
