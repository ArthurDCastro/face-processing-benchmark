# Licenças e atribuições

Fontes consultadas em 30 de novembro de 2026. O repositório pode distribuir o
código próprio, configurações, scripts, resultados numéricos, tabelas, gráficos,
documentação e manifestos revisados. Datasets, checkpoints, alfas retidos e PNGs
de comparação ficam fora do Git. Antes de publicar metadados, revisar caminhos
locais e identificadores que exponham nomes ou informação pessoal.

## Datasets

| Recurso e versão | Termos identificados | Verificação e publicação |
| --- | --- | --- |
| LFW, conjunto original usado no E1 | As fotos vieram da web. A página original não abriu na consulta. | A distribuição por scikit-learn está documentada. A permissão de reproduzir cada foto permanece pendente. [Projeto LFW](https://vis-www.cs.umass.edu/lfw/) · [scikit-learn](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.fetch_lfw_people.html) |
| PPM-100, versão pública do benchmark | O projeto informa fotos com licenças Creative Commons no Flickr que permitem uso comercial e alterações. Alfas anotados sob CC BY-NC-SA 4.0. | Termos do conjunto documentados. Conferir autor, licença e atribuição por foto, além das condições do alfa, antes de publicar qualquer painel. [PPM](https://github.com/ZHKKKe/PPM#license) |
| P3M-500-NP, divisão de validação do P3M-10k | O acordo do dataset declara MIT e exige citação de Li et al., ACM MM 2021. Os direitos autorais das fotos pertencem aos donos originais. | Acordo verificado. A reprodução de cada retrato identificável depende de conferir os direitos na origem. [Divisão oficial](https://github.com/ViTAE-Transformer/P3M-Net#ppt-setting-and-p3m-10k-dataset) · [Acordo de distribuição](https://jizhizili.github.io/files/p3m_dataset_agreement/P3M-10k_Dataset_Release_Agreement.pdf) |

O manifesto de execução registra a seleção e hashes dos manifestos e dos
conteúdos locais. Esses hashes identificam a cópia efetiva, sem representar
uma assinatura dos autores.

## Implementações e checkpoints

| Método | Implementação e licença | Peso, licença e status |
| --- | --- | --- |
| Viola-Jones | OpenCV 4, Apache-2.0 para a biblioteca. [OpenCV](https://github.com/opencv/opencv) | `haarcascade_frontalface_default.xml` da distribuição local. O XML traz licença Intel própria com condições de atribuição e redistribuição. SHA-256 local `0f7d4527844eb514d4a4948e822da90fbb16a34a0bbbbc6adc6498747a5aafb0`. [XML oficial](https://github.com/opencv/opencv/blob/4.x/data/haarcascades/haarcascade_frontalface_default.xml) |
| HOG + SVM | dlib, Boost Software License 1.0. [dlib](https://github.com/davisking/dlib) | Detector frontal embutido na distribuição dlib. Versão efetiva no manifesto. Licença separada do artefato e hash de checkpoint externo indisponíveis. |
| YuNet | OpenCV 4, Apache-2.0 para a biblioteca. Arquivos de YuNet no Zoo sob MIT. [OpenCV Zoo](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet#license) | `face_detection_yunet_2023mar.onnx`, MIT segundo o diretório do Zoo. SHA-256 local conferido `8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4`. |
| SCRFD | InsightFace, MIT para o código publicado. [InsightFace](https://github.com/deepinsight/insightface#license) | SCRFD-500MF, `buffalo_sc/det_500m.onnx`. Os pesos disponibilizados estão sujeitos às condições de pesquisa não comercial do InsightFace. SHA-256 local conferido `5e4447f50245bbd7966bd6c0fa52938c61474a04ec7def48753668a9d8b4ea3a`. |
| GrabCut | `cv2.grabCut`, OpenCV 4 sob Apache-2.0. Versão efetiva no manifesto. [OpenCV](https://github.com/opencv/opencv) | Sem checkpoint. |
| MBS | `dlib.min_barrier_distance`, Boost Software License 1.0 para dlib. Versão efetiva no manifesto. [dlib](https://github.com/davisking/dlib) · [Artigo MBS](https://doi.org/10.1109/ICCV.2015.165) | Sem checkpoint. |
| Closed-Form Matting | `pymatting.estimate_alpha_cf`, PyMatting 1.1.16 no registro, MIT. [PyMatting](https://github.com/pymatting/pymatting#license) | Sem checkpoint. |
| MODNet | Implementação original na revisão `28165a451e4610c9d77cfdf925a94610bb2810fb`, Apache-2.0. [MODNet](https://github.com/ZHKKKe/MODNet#license) | `modnet_photographic_portrait_matting.ckpt`. O projeto inclui seus modelos na declaração Apache-2.0. SHA-256 local `7c22235f0925deba15d4d63e53afcb654c47055bbcd98f56e393ab2584007ed8`, sem digest oficial identificado. |
| BiRefNet Portrait | Código distribuído no repositório do modelo, identificado como MIT. [BiRefNet Portrait](https://huggingface.co/ZhengPeng7/BiRefNet-portrait/tree/b6561965a70070d9143fd9e558f6ca3c481510db) | `model.safetensors` da revisão `b6561965a70070d9143fd9e558f6ca3c481510db`. O cartão identifica MIT. SHA-256 fixado `4a4eb3a5469b75f0cccaec6772c22fc30e6c12ed429c2c0ba71b43e3d8d97182`. |

As pranchas são geradas somente para revisão local em diretórios de
resultados ignorados pelo Git. Para reutilizá-las em um relatório, uma
apresentação ou no repositório, conferir a permissão e a atribuição de
cada fotografia e alfa, além da legibilidade e integridade do exemplo.
Casos sem verificação permanecem locais.
