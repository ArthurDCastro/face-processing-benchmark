# Relatório científico de E1, E2 e E3

Use o gerador na raiz do repositório, com os CSVs de uma execução exportada
por `run_all.py` ou de uma etapa individual.

```bash
python -m pip install -e '.[analysis]'
python scripts/generate_scientific_results.py \
  --run-dir results/benchmark/ppm100/RUN_ID \
  --experiments e1 e2 e3 --examples 3
```

O destino padrão é `RUN_DIR/analysis`. Use `--output` para escolher outro
diretório e `--experiments` para selecionar as etapas. Para gerar tabelas e
figuras sem renderizar exemplos, passe `--examples 0`. Para renderizar
somente a partir de artefatos gravados, passe `--recorded-only`. Os logs
mostram leituras, progresso e contagens de painéis. Use `-v` para ver o
identificador de cada exemplo e os motivos de falha.

## Figuras

Cada arquivo em `figures/` é exportado em PDF vetorial e PNG.

| Arquivo-base | Conteúdo |
| --- | --- |
| `e1_detectores` | Erros, sucesso, inferência e tempo total por detector |
| `e1_qualidade_desempenho` | Taxa de sucesso, erro médio em pixels e erro médio normalizado × tempo total médio por variante válida |
| `e2_qualidade` | IoU, Dice, BF1 e tempo total médio por configuração |
| `e2_qualidade_desempenho` | IoU, Dice e BF1 × tempo total médio por imagem. As linhas ligam as versões com e sem Closed-Form Matting (CFM) de GrabCut e MBS |
| `e3_qualidade` | IoU, Dice, BF1 e tempo médio em C0 e C2. O eixo de tempo mostra potências de dez |
| `e3_qualidade_desempenho` | IoU, Dice e BF1 no domínio completo de cada condição × tempo médio por imagem. C0 é vazado e C2 é preenchido |
| `e3_iou_pareado` | Diferença média de IoU C2 − C0, com número de pares e IC de 95%, em painéis para a região comum e para o domínio completo de cada condição |

Nas figuras de qualidade × desempenho, os três painéis compartilham um
eixo de tempo logarítmico para tempos positivos. Em E1, a taxa de sucesso
usa as variantes registradas quando o limiar está habilitado. Os erros e o
tempo médio usam as variantes válidas que têm a respectiva medição. Em E2,
cada painel usa as imagens com tempo total e a métrica de qualidade daquele
painel disponíveis. A visão de qualidade do E2-S3 usa uma linha por imagem
e configuração, da primeira repetição. O tempo total inclui o refinamento
quando aplicável. Em E3, `pipeline_ms` inclui o pré-processamento e a
segmentação.

## C0 e análise pareada no E3

O gerador procura o E2 da mesma execução e aceita um E2 alternativo via
`--e2-run CAMINHO_E2`. Para recuperar C0, verifica dataset, manifesto,
identidade das entradas, configuração, parâmetros, checkpoint e política
de métricas. A recuperação preenche métricas do domínio completo. Uma
medição compatível pode preencher o tempo do pipeline de C0. Quando o
ambiente ou paralelismo difere, o tempo disponível aparece nos gráficos como
**Referência E2**. O relatório registra a origem e os motivos de rejeição.

O IoU pareado compara a mesma foto na mesma configuração. O painel da
região comum exige IoU válido nessa região em ambas as condições. Quando
C0 não tem essa medição, o painel indica a ausência de pares. O painel de
domínio completo compara a foto original em C0 com a saída completa em
C2. Como os domínios podem ter áreas diferentes, interprete esse resultado
como a diferença entre as saídas completas. O IC usa bootstrap por foto.
Detalhes da estatística estão em [Métricas de avaliação](METRICAS_AVALIACAO.md#estatística-descritiva-e-intervalos-de-confiança).

## Tabelas e exemplos

As tabelas LaTeX independentes ficam em `tables/`, com macros em
`tables/data/`. O gerador preserva edições manuais do layout. Os links
relativos dos PDFs apontam para cópias verificadas dos CSVs em
`tables/data/sources/`. Compile a partir de `analysis/tables/` com
`pdflatex e1.tex`, `pdflatex e2.tex` ou `pdflatex e3.tex`. A opção
`--check-latex` verifica a compilação com pdfLaTeX ou Tectonic disponível
no `PATH`. Para inserir gráficos em outro documento LaTeX, use
`\includegraphics` do pacote `graphicx` com os PDFs vetoriais. Use PNG
para as imagens dos exemplos.

O arquivo `examples/eN/selection.json` registra até `--examples N` fotos
por categoria, método ou configuração e condição. As categorias são
melhores, piores e mais próximas da mediana. O ranking usa erro
normalizado em E1 e IoU no domínio completo em E2 e E3. O gerador grava
a seleção antes de montar os painéis. Na falta de um alinhamento ou alfa
gravado, recria apenas os exemplos selecionados com as dependências e
os checkpoints dos métodos. E1 exporta a montagem e a foto original.
E2 e E3 exportam a montagem e os PNGs `_source`, `_alpha_predicted`,
`_alpha_reference` e `_cutout`. Os dois alfas são gravados em 16 bits.

O `summary.json` inclui caminhos e hashes das fontes, denominadores,
falhas, dados indisponíveis, recuperação de C0 e estatísticas pareadas.
