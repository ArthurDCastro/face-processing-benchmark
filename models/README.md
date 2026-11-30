# Modelos

O diretório `checkpoints/` é ignorado pelo Git. Importações e verificações de
configuração devem ocorrer sem inicializar modelos ou baixar pesos. Para novos
checkpoints, registre fonte, versão, licença, SHA-256 e instruções de obtenção.

## YuNet

O YuNet usa o modelo oficial `face_detection_yunet_2023mar.onnx` em
`models/checkpoints/`. A versão, o SHA-256 e os parâmetros estão em
[`configs/methods.yaml`](../configs/methods.yaml). O OpenCV Zoo distribui este
modelo sob a [licença MIT](https://github.com/opencv/opencv_zoo/blob/main/models/face_detection_yunet/LICENSE).
Na raiz do repositório:

```bash
mkdir -p models/checkpoints
curl -fL 'https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx' \
  -o models/checkpoints/face_detection_yunet_2023mar.onnx
```

## SCRFD-500MF

O checkpoint `det_500m.onnx` vem do pacote oficial `buffalo_sc.zip` da
[release `model-zoo` do InsightFace](https://github.com/deepinsight/insightface/releases/tag/model-zoo).
O SHA-256 do ONNX está em [`configs/methods.yaml`](../configs/methods.yaml) e é
verificado antes de abrir a sessão ONNX Runtime. Apenas o detector é extraído
do pacote.

O código de referência é MIT. Os pesos oficiais são disponibilizados para
pesquisa não comercial. Uso comercial requer uma licença separada do
InsightFace. [Política de licença do InsightFace](https://github.com/deepinsight/insightface#license)

Em uma cópia nova do repositório, a partir da raiz:

```bash
mkdir -p models/checkpoints
curl -fL 'https://github.com/deepinsight/insightface/releases/download/model-zoo/buffalo_sc.zip' -o /tmp/fpb-buffalo-sc.zip
unzip -p /tmp/fpb-buffalo-sc.zip det_500m.onnx > models/checkpoints/det_500m.onnx
```

## MODNet Photographic Portrait Matting

Use a arquitetura oficial na revisão
[`28165a451e4610c9d77cfdf925a94610bb2810fb`](https://github.com/ZHKKKe/MODNet/commit/28165a451e4610c9d77cfdf925a94610bb2810fb)
e o arquivo `modnet_photographic_portrait_matting.ckpt` da
[pasta oficial de pesos](https://github.com/ZHKKKe/MODNet/tree/28165a451e4610c9d77cfdf925a94610bb2810fb/pretrained).
O projeto oficial disponibiliza o código e os modelos sob
[Apache 2.0](https://github.com/ZHKKKe/MODNet#license).

Na raiz deste repositório, prepare a cópia local do código:

```bash
mkdir -p models/checkpoints
git clone https://github.com/ZHKKKe/MODNet.git models/checkpoints/modnet-source
git -C models/checkpoints/modnet-source checkout --detach 28165a451e4610c9d77cfdf925a94610bb2810fb
```

Baixe `modnet_photographic_portrait_matting.ckpt` pelo link do Google Drive
na pasta oficial e salve em `models/checkpoints/`. Se já tiver `gdown`,
o mesmo download pode ser feito pela linha de comando:

```bash
gdown 'https://drive.google.com/uc?id=1mcr7ALciuAsHCpLnrtG_eop5-EYhbCmz' -O models/checkpoints/modnet_photographic_portrait_matting.ckpt
```

O upstream não lista um SHA-256. Para congelar a cópia obtida para outras
execuções, calcule
`sha256sum models/checkpoints/modnet_photographic_portrait_matting.ckpt`
e registre o digest em `parameters.weights_sha256` no YAML do MODNet.
O carregador registra o digest efetivo, verifica o valor configurado e exige
compatibilidade estrita com o estado do modelo. A execução usa arquivos locais.

## BiRefNet Portrait

A variante oficial [ZhengPeng7/BiRefNet-portrait](https://huggingface.co/ZhengPeng7/BiRefNet-portrait)
é distribuída sob MIT. O benchmark usa a
[revisão `b6561965a70070d9143fd9e558f6ca3c481510db`](https://huggingface.co/ZhengPeng7/BiRefNet-portrait/tree/b6561965a70070d9143fd9e558f6ca3c481510db)
e verifica o SHA-256 publicado para `model.safetensors`
(`4a4eb3a5469b75f0cccaec6772c22fc30e6c12ed429c2c0ba71b43e3d8d97182`).

Depois de instalar o extra `birefnet`, baixe os arquivos da revisão:

```bash
python scripts/test_birefnet.py --download-only
```

O comando usa o cache `models/checkpoints/huggingface/`, ignorado pelo Git.
A etapa de inferência carrega o snapshot desse cache. O checkpoint ocupa
cerca de 885 MB em disco.

O formato oficial declara classes próprias de modelo e configuração. O
Transformers usa `trust_remote_code=True` para executar os dois arquivos
Python da revisão local fixada. Esses arquivos são código externo e têm as
permissões do processo Python. Revise-os antes de usar uma revisão diferente.
A verificação SHA-256 cobre os pesos em Safetensors.

### Diagnóstico CUDA em servidores Linux

Execute dentro do ambiente do benchmark e no mesmo nó, contêiner ou
alocação de GPU que será usado no experimento.

```bash
nvidia-smi
python -m pip check
python scripts/check_gpu.py
CUDA_VISIBLE_DEVICES=0 python scripts/check_gpu.py --device cuda \
  --model modnet --model birefnet_portrait
```

O diagnóstico informa a visibilidade da GPU, o driver, a compute
capability, as arquiteturas conhecidas pelo build do PyTorch e as versões
de PyTorch, TorchVision e Transformers. Testa transferência, convolução,
multiplicação matricial e interpolação em CUDA com sincronização. Selecione
uma GPU com `CUDA_VISIBLE_DEVICES` para isolar uma placa. O carregamento
opcional usa os pesos locais configurados no YAML e processa uma única
imagem sintética por modelo, preservando a resolução interna. O relatório
registra a etapa de falha e inclui traceback para erros de importação ou
carregamento. O comando sai com status diferente de zero em caso de erro.

Para escolher o ambiente:

1. Identifique GPU, compute capability, driver e versão de Python no
   servidor. O campo CUDA do `nvidia-smi` indica a versão suportada pelo
   driver. `torch.version.cuda` identifica a versão do build instalado.
2. Instale um par oficial **PyTorch e TorchVision** do mesmo canal e
   build CUDA dentro de um ambiente virtual. Use o seletor oficial do
   PyTorch ou a tabela de versões anteriores conforme o hardware, a
   versão de Python e os mínimos do projeto. Confira os requisitos do
   driver na documentação NVIDIA. Alguns builds deixam de incluir
   kernels para GPUs antigas. A lista de arquiteturas é informativa e
   o resultado dos kernels no servidor é o teste decisivo.
3. Instale o projeto com `python -m pip install -e '.[modnet,birefnet]'`
   no mesmo ambiente, confira `pip check` e repita o diagnóstico. O
   BiRefNet usa o Transformers 5.0.0 e o código local da revisão fixada
   do checkpoint. A instalação dos extras não valida a compatibilidade
   binária do par PyTorch/TorchVision por si só.

`cpu` pula o teste CUDA durante a seleção do dispositivo. `cuda`
exige GPU funcional. `auto` pode escolher CPU se a pré-verificação
CUDA falhar e registra o motivo. Uma falha durante a transferência ou
a inferência em uma GPU já selecionada é reportada na etapa afetada.
Isso mantém o dispositivo fixo para as imagens e preserva a comparação
de desempenho. Os executores gravam ambiente, driver quando consultável,
dispositivo efetivo, build CUDA e metadados de GPU nos resultados.
A retomada exige identidade de ambiente compatível.

Fontes oficiais [seletor PyTorch](https://pytorch.org/get-started/locally/),
[pares de versões PyTorch/TorchVision](https://pytorch.org/get-started/previous-versions/)
e [compatibilidade CUDA e drivers NVIDIA](https://docs.nvidia.com/deploy/cuda-compatibility/latest/minor-version-compatibility.html).
