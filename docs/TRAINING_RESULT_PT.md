# SENTINEL — resultado do treinamento e compactação

**Data: 15/09/2026. Status: protótipo de pesquisa de sangue aparente.**

## Resultado principal

Entregamos `SENTINEL-Blood-W8.mlpackage`, modelo Core ML de **2,68 MB**, com
entrada RGB 640×640 e uma classe: sangue aparente. É **46.4% menor**
que a referência Core ML FP16 de 5,00 MB. Os dois foram executados e avaliados
no Mac. O modelo W8 é o menor aprovado entre as quatro precisões testadas.
**Não foi compilado em um aplicativo nem medido no iPhone.**

O treinamento local foi realmente executado, mas **não melhorou o modelo público
especializado**. Por isso, o arquivo móvel selecionado deriva do modelo público
original, com compactação local. O melhor peso do retreinamento está incluído
separadamente como `Candidato-retreinado-nao-selecionado.pt`. Não atribuímos ao
retreinamento os resultados melhores obtidos pelo modelo de origem.

## O que foi treinado

- Experimento inicial: YOLO26n COCO, duas épocas completas, 2.048 imagens,
  480 pixels; mAP@50 de validação chegou a 31,8%. Foi interrompido ao encontrar
  um ponto de partida público especializado melhor, preservando os resultados.
- Ajuste especializado: BloodshotNet YOLO26n, **cinco épocas completas**,
  2.048 imagens, 480 pixels, batch 8, seed 42, AdamW, taxa inicial 0,0001,
  primeiros 10 módulos congelados, GPU Apple M1. Melhor mAP@50 de validação:
  **57,4%**, contra **62,1%** do modelo público original na comparação a 480.
- O CSV, parâmetros, ambiente e checkpoint do ajuste estão incluídos. Foi uma
  rodada piloto com uma seed, não uma busca exaustiva de hiperparâmetros.
- Foram comparadas resoluções nativas 320, 480 e 640. Em 320 houve perda de
  recall. Para a integração móvel escolhemos 640 para preservar mais detecções
  no limiar fixo. Ainda falta avaliar o custo disso no aparelho real.

## Base pública e auditoria

Fonte: [BloodshotNet Dataset, equipe Bit](https://huggingface.co/datasets/petre-bit/BloodshotNet-Dataset).
Licença declarada: CC BY 4.0. Atribuições originais estão em `ATRIBUICAO-DATASET.md`.
Revisão fixa: `509fc2c32e3d36dd4c2d66c0719dfc28a1b9b819`.

A ficha anuncia 23.514 imagens; encontramos 23.511 imagens nos diretórios do
ZIP. O arquivo mistura caixas e polígonos, apesar de anunciar apenas caixas.
Convertemos **24.574 polígonos em caixas**; removemos 16 imagens com anotações
inválidas e 2.471 imagens com conteúdo duplicado ou hash visual igual. A regra
de hash é conservadora e pode remover imagens distintas visualmente parecidas.
Não garante eliminar toda duplicidade ou correlação.

Piloto: 2.048 imagens de treino, 400 de validação e 400 de teste. Os negativos
incluem objetos e roupas vermelhas. Na validação há 731 caixas únicas; no teste,
749. O inventário bruto registra respectivamente 733 e 751 caixas, porque havia
duas caixas repetidas em cada conjunto; elas foram desconsideradas na avaliação.

Não existem IDs suficientes de pessoa, paciente e cena para comprovar separação
por esses grupos. Mantivemos os splits publicados, priorizando teste e validação
na remoção de duplicatas. O modelo de origem foi treinado nessa mesma coleção;
as métricas são **avaliação interna preliminar**, não teste externo independente.
A base reúne cenas forenses, médicas e cinematográficas; não é uma base validada
de ferimentos militares.

## Comparação de compactação — validação

Mesmas 400 imagens, entrada quadrada 640×640, limiar de confiança 0,25,
IoU mínimo de correspondência 0,50 e NMS 0,70. Precisão e recall abaixo usam o
limiar fixo; não são o melhor ponto da curva escolhido sobre o teste.

| Versão | Tamanho sem ZIP | mAP@50 | Precisão | Recall |
|---|---:|---:|---:|---:|
| FP16 (referência) | 5.00 MB | 61.94% | 69.26% | 57.32% |
| W8 — selecionado | 2.68 MB | 61.60% | 69.10% | 56.91% |
| W6 — rejeitado | 2.04 MB | 52.01% | 57.61% | 55.40% |
| W4 — rejeitado | 1.44 MB | 8.93% | 12.33% | 30.64% |

W8/W6/W4 representam compactação dos pesos por paleta de valores. Não significam
que toda a aritmética do modelo seja inteira; o programa usa computação de ponto
flutuante e saída FLOAT32. A compactação é independente do tamanho da entrada.

Critério exploratório adotado antes de olhar o teste: perda de no máximo 1 ponto
percentual em precisão, recall e mAP@50 frente à FP16, dentro desta validação.
W8 passou; W6 e W4 falharam. Isso não estabelece equivalência estatística nem
aceitação clínica. As versões rejeitadas não estão no pacote de uso.

A comparação PyTorch/Core ML também foi refeita com redimensionamento quadrado
igual (`rect=False`), para separar perdas de conversão de mudanças na imagem de
entrada. Os JSONs preservam as avaliações; os experimentos iniciais de resolução
usaram o preenchimento retangular nativo e estão identificados separadamente.

## Teste reservado — modelo W8 selecionado

| Medida | Resultado |
|---|---:|
| Imagens de teste | 400 |
| Caixas de referência únicas | 749 |
| Detecções corretas (IoU ≥ 0,50) | 426 |
| Falsos positivos | 134 |
| Caixas não localizadas adequadamente | 323 |
| Precisão | 76.1% |
| Recall | 56.9% |
| mAP@50 | 68.2% |
| mAP@50:95 | 50.1% |
| Imagens negativas com falso alerta | 8 de 160 (5,0%) |

Precisão indica quantas caixas previstas corresponderam às anotações; recall
indica quantas caixas anotadas foram localizadas adequadamente. mAP resume uma
curva de detecção/localização, não é “acurácia clínica”. A referência FP16 teve
429 detecções corretas; W8 teve 426, uma diferença de três caixas nessa amostra.

**O recall de 56,9% é insuficiente para confiar no sistema em resgate:** cerca de
43% das caixas anotadas não foram localizadas adequadamente. Ausência de alerta
não pode indicar ausência de sangue ou ferimento. As métricas não demonstram
segurança, robustez em guerra ou desempenho em fumaça/escuridão.

## Contrato para integração no iPhone 16 Pro / 17 Pro

- Arquivo escolhido: `SENTINEL-Blood-W8.mlpackage`.
- Entrada `image`: RGB, 640×640; preservar proporção e completar bordas com 114.
  A normalização 1/255 está embutida no modelo; não aplicá-la duas vezes.
- Saída `var_1400`: tensor FLOAT32 `[1, 5, 8400]`. Canais: centro X, centro Y,
  largura, altura (pixels da entrada) e probabilidade de sangue. Não há canal
  separado de objectness. Remover o preenchimento ao voltar às coordenadas da câmera.
- Aplicar limiar 0,25 e supressão de caixas sobrepostas com IoU 0,70; máximo 300.
  NMS não está embutido. O limiar não foi calibrado como probabilidade clínica.
- Manter orientação e espelhamento consistentes; testar retrato/paisagem.
- Os pesos devem vir no app. A câmera e a interface iOS ainda precisam ser
  implementadas; o arquivo sozinho não é um app instalável.
- Medir FPS sustentados, latência, aquecimento e bateria por 30 minutos no 16 Pro
  e 17 Pro. O tamanho do arquivo não é consumo total de memória.

O modelo não substitui o detector de pessoas original do SENTINEL. Não reconhece
tipos de ferida, não confirma sangramento ativo, não estima hemorragia interna,
volume perdido, choque, gravidade ou categoria de triagem.

## Reprodução e licenças

Scripts em `reproducao/`. Definir `SENTINEL_WORK_DIR` para uma pasta de trabalho.
Manter dados em `public-data/`, arquivos de configuração em `ml-config/` e saídas
em `runs/`. Os scripts não precisam estar dentro do diretório original do projeto
quando essa variável estiver definida. Os caminhos registrados nos JSONs e YAMLs
são rastros da execução e devem ser ajustados ao reproduzir em outro computador.

Criar ambiente Python 3.12 isolado. As versões usadas no treino e na exportação
estão registradas separadamente. Para exportar, NumPy foi fixado em 2.3.5 por
compatibilidade com Core ML Tools 9.0. Usamos PyTorch 2.14 e executamos e
avaliamos os artefatos Core ML produzidos, em vez de presumir equivalência
apenas pelo sucesso da exportação.

O modelo de origem é [BloodshotNet / dennis-at-bit](https://huggingface.co/dennis-at-bit/BloodshotNet),
revisão `dc8d0885daae3b64c5da7f691f7d9591ac49c43f`, sob AGPL-3.0. Preservamos a
ficha e a licença. A licença Apache do SENTINEL original não relicencia os pesos
ou as dependências Ultralytics. As declarações dos publicadores não equivalem
a auditoria independente dos direitos sobre cada imagem agregada.

Próximo ganho necessário: base de resgate com procedência e cenas independentes,
revisão dos falsos negativos e treinamento/validação de lesões externas em módulo
próprio. Simplesmente reduzir mais os pesos prejudicou este detector.
