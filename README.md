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

- **E2:** em desenvolvimento, o E2-S3 usa uma inferência medida por foto e configuração para avaliar qualidade e tempo. No E2-S1/S3 com ambos os clássicos selecionados, GrabCut e MBS ocupam as duas vagas iniciais. Cada vaga liberada inicia o próximo método pendente, na ordem MODNet e BiRefNet. No modo final, E2-S1 mede qualidade e E2-S2 mede desempenho em CPU com dois aquecimentos, cinco repetições e uma thread.
- **E3:** usa YuNet por padrão e prepara C2 uma vez por foto, em uma fila de até dez fotos. Mantém MODNet e BiRefNet carregados e roda os modelos sequencialmente em cada foto. Em desenvolvimento, `--threads N` no orquestrador permite processar até N fotos em paralelo no E3. Em desenvolvimento, `--detector` permite selecionar outro detector.
- **C0 no E3:** a rodada integrada padrão em modo `test` retém os alfas do E2. Para rodar somente E3 com C0, passe `--experiments e3 --e2-run CAMINHO_DO_E2` e aponte para um E2-S1 ou E2-S3 compatível com alfas retidos.

Em desenvolvimento, `--threads N` permite que GrabCut e BiRefNet
trabalhem em até N fotos por método no E2-S1/S3 e no E3. A memória
necessária aumenta com as inferências simultâneas.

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
