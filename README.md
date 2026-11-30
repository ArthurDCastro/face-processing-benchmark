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
python scripts/run_all.py --mode test --detector yunet --recompute-c0
```

O exemplo usa YuNet como detector provisório e autoriza recalcular C0 no E3.
Use `--experiments e1 e2` para selecionar etapas ou `--resume` para retomar
a última execução incompleta do modo. Os resultados numéricos e logs ficam
em `results/benchmark/<modo>/run-*/`.

Antes de usar `ppm500`, registre o detector escolhido no E1 e fixe a
tolerância do Boundary F1, o aquecimento e o número de threads.
[Configuração e retomada](docs/CONFIGURACAO_EXPERIMENTOS.md)

## Documentação

- [Protocolo experimental](docs/PROTOCOLO_EXPERIMENTAL.md)
- [Métricas](docs/METRICAS_AVALIACAO.md)
- [Métodos](docs/METODOS_SELECIONADOS.md)
- [Datasets](docs/DATASETS_SELECIONADOS.md)
- [Etapas do projeto](ETAPAS.md)
