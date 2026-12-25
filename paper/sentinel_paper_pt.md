# Detectar antes de classificar: limites na detecção de pessoas no chão em um auxílio de triagem em tempo real e sem rede

**Autor:** Igor Eduardo, pesquisador independente
**Versão:** rascunho em Markdown, 16 de novembro de 2026. Não submetido.
**Relação com o manuscrito:** este texto junta os estudos feitos entre 6 e 13 de novembro de 2026. A versão em inglês preparada para submissão está em [`paper/jrtip-v6/`](jrtip-v6/). Ela não inclui o estudo do professor de keypoints (Seção 5.9) nem o plano da Seção 9.

> O Sentinel não é um dispositivo médico e não deve ser usado para decidir triagem clínica. Nenhum dado aqui mostra vítimas reais.

---

## Resumo

**Objetivo.** Em incidentes com múltiplas vítimas, a comunicação costuma falhar, então um apoio visual à triagem precisa rodar no próprio aparelho. O Sentinel detecta pessoas e mostra a postura de cada uma como um mapa de atenção para o socorrista. Este trabalho mede onde ele falha.

**Métodos.** O Sentinel roda o YOLO26n em MLX e classifica cada pessoa pela proporção altura/largura da caixa. Comparamos essa regra com classificadores sobre keypoints em 2.655 pessoas do POLAR. Comparamos também uma cabeça de postura que lê as features do próprio detector com um classificador de recortes, em 1.200 pessoas e quatro classes. Depois medimos quantas pessoas no chão o detector encontra no POLAR e no E-FPDS, um conjunto filmado com câmera baixa, e comparamos três formas de recuperá-las. Por fim, testamos um professor de keypoints para a cabeça de postura. As escolhas foram congeladas na validação antes de abrir o teste.

**Resultados.**
- **Keypoints:** no POLAR, um MLP sobre keypoints sobe o macro-F1 de 0,652 (regra) para 0,853, com custo de cerca de 2 ms por imagem. No E-FPDS a regra vence nas mesmas caixas: F1 de caídos de 0,795 contra 0,749.
- **Cabeça de postura:** chega a macro-F1 de 0,827, contra 0,772 do classificador de recortes.
- **Detecção:** no limiar em uso, o detector encontra só 0,550 dos caídos no E-FPDS, contra 0,890 das demais pessoas.
  - Passadas com a imagem girada chegam a 0,916, mas exigem três passadas por quadro.
  - Uma cabeça de detecção ajustada chega a 0,848 com uma passada (8,3 ms contra 25,4 ms por quadro num Apple M4). Em troca, dobra as caixas falsas e desenha caixas sobre chamas.
- **Professor de keypoints:** não melhorou a cabeça de postura (+0,25 ponto, intervalo de 95% de −0,66 a 1,15).

**Conclusão.** Para pessoas no chão, o primeiro limite é a detecção, não a classificação de postura. Os ganhos medidos no POLAR não se transferiram para o E-FPDS.

---

## 1. Introdução

Em incidentes com múltiplas vítimas há mais feridos que socorristas, e alguém precisa decidir quem recebe atenção primeiro [1]. Os protocolos START [2] e SALT [3] fazem isso com uma avaliação manual rápida. O primeiro passo do START já é visual: separar quem consegue andar.

Os lugares onde a triagem mais importa costumam ter comunicação degradada ou nenhuma (DDIL, de *denied, degraded, intermittent or limited*). Um sistema que depende da nuvem falha justamente ali. Por isso o apoio visual precisa rodar no aparelho, em tempo real e sem enviar nada pela rede. Isso transforma a questão num problema de processamento de imagem em tempo real: o orçamento de cada quadro precisa caber detecção, postura e desenho na tela.

O blueprint do projeto propôs cinco hipóteses, de H1 a H5, para um paper completo. Este trabalho testa partes de H1 (o modelo de uma passada contra os baselines) e de H3 (latência). H2 (prioridade temporal), H4 (estudo com socorristas) e H5 (postura como o sinal visual mais forte) exigem dados e estudos que ainda não existem. A Seção 7 mostra o estado de cada hipótese.

Perguntas deste trabalho:

1. Quanta acurácia de postura cabe no orçamento de um quadro, e a que custo?
2. Uma cabeça de postura que lê as features do detector supera um classificador de recortes?
3. Quantas pessoas no chão o detector encontra? Dá para recuperá-las sem sair de uma passada por quadro?
4. Os ganhos medidos no POLAR se transferem para outro conjunto de dados?
5. Um professor que vê keypoints melhora a cabeça de postura (*privileged learning*)?

É uma contribuição de sistema e de avaliação. Não alegamos novidade em nenhum componente isolado: proporção da caixa e postura já são usadas em detecção de quedas [12, 13], e avaliação de vítimas por postura já foi mostrada em drones [10, 11].

## 2. Trabalhos relacionados

**Triagem assistida por IA.** A maior parte mira o pronto-socorro, com sinais vitais e histórico. Em campo:
- Lu et al. [10] fizeram triagem com drone e rede 5G.
- Mösch et al. [11] relataram 89% de acurácia num piloto de drone com 15 voluntários, combinando sinais vitais por câmera com classificação de postura.

Nenhum dos dois roda inteiramente no aparelho nem trata a ausência de rede.

**Detecção em tempo real.** O YOLO26 [4, 6] faz detecção ponta a ponta, sem NMS. O modelo nano relata 40,9 mAP50-95 no COCO. O framework MLX [7] e a implementação YOLO26-MLX [5] permitem rodar em Apple Silicon.

**Postura.** As opções sobem em custo e precisão:
- A proporção da caixa [13] é a mais barata.
- Estimadores de keypoints, como HRNet [14], permitem classificação mais fina, a um custo maior.
- Os nossos baselines aprendidos usam a opção mais barata: uma cabeça pequena sobre os keypoints que um modelo de pose nano já produz.

**Pessoas caídas.** Maldonado-Bascón et al. [15] detectam pessoas caídas a partir de um robô e publicaram o FPDS. Usamos a versão estendida, o E-FPDS. A nossa pergunta é outra: se um detector genérico, já em uso num pipeline de tempo real, deixa de ver essas pessoas, e como recuperá-las dentro do orçamento do quadro.

## 3. Sistema

### 3.1 Princípios

1. **Nada sai do aparelho.** A demonstração foi gravada com o WiFi desligado.
2. **Postura, não gravidade.** Uma câmera RGB vê a postura do corpo, não pulso, sangramento ou via aérea.
3. **Auxiliar, não decidir.** A saída é um mapa de quem está de pé e de quem está no chão. A decisão é do socorrista.

A tela usa rótulos coloridos no estilo START:
- deitado → "T1 IMMEDIATE" (vermelho)
- sentado → "T2 DELAYED" (laranja)
- de pé → "T3 AMBULATORY" (verde)

Esse mapeamento é fixo e não é uma categoria de triagem.

### 3.2 Pipeline e detector

O demonstrador (`webcam_demo.py`) roda um laço síncrono na thread principal. A cada quadro ele lê a câmera e roda o YOLO26n em MLX com os pesos COCO originais (entrada 640, 2,6 M parâmetros). Depois mantém as pessoas com confiança ≥ τ = 0,40, classifica a postura e desenha a sobreposição. Cada quadro é tratado de forma independente: a versão avaliada não guarda identidade nem estado entre quadros.

### 3.3 Regra da proporção

Com α = altura/largura da caixa:

> f(α) = de pé se α > 1,6; sentado se 1,0 ≤ α ≤ 1,6; deitado se α < 1,0.

Valores de α numa visão frontal:
- **De pé:** α ≈ 4,0.
- **Deitado:** α ≈ 0,25.
- **Sentado:** α ≈ 2,0. Fica acima do corte de 1,6, o que já antecipa a confusão entre sentado e de pé.

A regra falha em três casos:
- corpo cortado pela borda do quadro;
- posição fetal;
- pessoas sobrepostas.

### 3.4 Alternativas por keypoints

**Regra de keypoints.** Usa o YOLO26n-pose (17 keypoints do COCO):
- Se o tronco está a mais de 60° da vertical, a pessoa está deitada.
- Senão, se a coxa está a mais de 50°, está sentada.
- Senão, está de pé.
- Se ombros ou quadris têm confiança < 0,3, a regra volta a usar a proporção.

**Classificadores aprendidos.** Cada pessoa vira 52 números: os deslocamentos x e y dos 17 keypoints em relação ao centro da caixa, as 17 confianças e log α. Treinamos sobre eles, com o scikit-learn [9], uma regressão logística (LR) e um MLP de 64–32 unidades. Como ablação, uma LR apenas sobre log α mostra quanto do ganho vem de reajustar os cortes da regra.

### 3.5 Cabeça de postura em uma passada

Uma cabeça pequena lê as features do detector congelado, de modo que uma passada entrega caixas e postura:
- Para cada caixa, amostra uma grade 7×7 de cada nível do *neck* (P3, P4 e P5).
- Uma convolução 1×1 reduz o resultado a 32 canais.
- O vetor achatado recebe ainda o log da proporção e o log da área relativa da caixa.
- Uma camada de 128 unidades leva às quatro classes: deitado, sentado, de pé e outro.

São 215.972 parâmetros, e a cabeça roda em MLX. O baseline é um classificador de recortes MobileNetV3-Small com 1.001.380 parâmetros.

### 3.6 Opções para pessoas no chão

- **U40:** uma passada com a imagem em pé, τ = 0,40. É o que está em uso.
- **U15:** igual, com τ = 0,15.
- **R30:** a imagem também passa girada a 90° e a 270°. As caixas voltam às coordenadas originais e se juntam por NMS com IoU de 0,5, com τ = 0,30. A postura continua lendo as features da imagem em pé. Custa três passadas por quadro.
- **R25:** igual a R30, com τ = 0,25.
- **FT10:** só o módulo Detect do YOLO26n (309.659 parâmetros) é retreinado, e roda com τ = 0,10. O *neck* fica igual, então a cabeça de postura congelada continua válida. É uma passada por quadro.

### 3.7 Problemas de engenharia

1. **Captura de câmera.** Capturar fora da thread principal derruba o processo no macOS (AVFoundation). Por isso a captura roda na thread principal.
2. **Avaliação preguiçosa do MLX.** Ela trava ao ler caixas em contexto com várias threads. A solução é chamar `mx.eval()` em tudo antes de iterar.
3. **Ajuste antigo.** Uma primeira tentativa de ajustar o YOLO26n colapsou. O ajuste posterior, com o mapeamento de caixas verificado por testes, não colapsou.

## 4. Dados e protocolo

### 4.1 Conjuntos de dados

| Conjunto | O que é | Uso aqui | Licença declarada |
|---|---|---|---|
| POLAR [16] | Fotos da web com ações anotadas | Postura; detecção de quem está deitado | CC BY 4.0 |
| E-FPDS [15] | Pessoas reais, quase sempre em ambientes internos, câmera a cerca de 76 cm; rótulos "caído" e "não caído" | Detecção de caídos; teste fora do POLAR | Nenhuma na página |
| AIDER [17] | 6.433 imagens aéreas de desastres e cenas normais, sem rótulos de pessoas | Teto para caixas falsas | CC BY 4.0 |
| C2A [18] | 2.043 imagens aéreas sintéticas de teste, com 72.523 pessoas coladas sobre cenas de desastre | Pessoas pequenas | Sem arquivo de licença |

Detalhes do POLAR:
- **Estudo de postura (Seção 5.1):** o teste tem 2.655 pessoas com três classes (936 de pé, 1.043 sentadas, 676 deitadas).
- **Estudos posteriores:** usam as anotações oficiais, sem duplicatas e só com imagens de uma pessoa.
- **Teste de detecção:** 7.049 pessoas (674 deitadas, 1.037 sentadas, 932 de pé, 4.406 outras).
- **Conjunto balanceado dos modelos de postura:** 4.800 pessoas no treino, 1.000 na validação e 1.200 no teste.

Detalhes do E-FPDS:
- **Teste:** 973 quadros em cinco partes, com 391 pessoas caídas e 830 não caídas.
- **"Não caído"** inclui pessoas deitadas no sofá ou na cama.
- **Validação:** 1.175 quadros em duas partes.

### 4.2 Disciplina de protocolo

- **Regras escritas antes:** opções, critérios de corte e regras de escolha foram escritos antes dos resultados correspondentes.
- **Escolha na validação:** a escolha foi congelada na validação, e o teste foi aberto uma vez para cada opção.
- **Teste já usado:** o teste do E-FPDS já tinha sido usado em estudos anteriores, então nenhuma escolha foi feita a partir dele.
- **Ordem real dos estudos:**
  - O E-FPDS entrou depois dos resultados no AIDER e no C2A.
  - A decomposição do ganho de R30 e o ajuste do detector foram planejados depois de conhecido o teste do E-FPDS para U40 e R30.

### 4.3 Estatística

- **Métricas:** precisão, recall e F1 por classe, macro-F1 e acurácia.
- **Intervalos de 95%:** por bootstrap com 2.000 reamostragens agrupadas por imagem. As comparações pareadas usam as mesmas reamostragens, mais o teste exato de McNemar.
- **Sementes:**
  - cabeças de postura: cinco (42 a 46);
  - detector ajustado: três (42 a 44).
- **Correlação no E-FPDS:** os quadros vêm de sequências curtas com poucos atores, então os intervalos ali subestimam a incerteza. Por isso também damos os resultados por parte.

## 5. Resultados

### 5.1 Postura no POLAR, no limiar em uso (τ = 0,40, n = 2.655)

| Método | Acurácia | Macro-F1 (IC 95%) | Sem caixa |
|---|---:|---:|---:|
| Regra, caixas anotadas | 0,663 | 0,667 (0,650–0,684) | 0 |
| Regra, caixas do YOLO26n (em uso) | 0,637 | 0,652 (0,634–0,671) | 176 |
| Corte aprendido (LR sobre log α) | 0,687 | 0,703 (0,686–0,720) | 133 |
| Regra de keypoints | 0,676 | 0,683 (0,664–0,702) | 133 |
| LR sobre keypoints | 0,835 | 0,847 (0,834–0,861) | 133 |
| MLP sobre keypoints | 0,841 | 0,853 (0,838–0,867) | 133 |

Recall por classe:

| Método | De pé | Sentado | Deitado |
|---|---:|---:|---:|
| Regra, caixas do YOLO26n | 0,841 | 0,475 | 0,607 |
| Corte aprendido | 0,739 | 0,702 | 0,590 |
| Regra de keypoints | 0,926 | 0,550 | 0,522 |
| MLP sobre keypoints | 0,923 | 0,855 | 0,704 |

Comparados com a regra em uso:
- O MLP ganha +0,201 de macro-F1 (0,182 a 0,218). Acerta 646 pessoas que a regra erra, e erra 106 que a regra acerta (McNemar p = 2,8 × 10⁻⁹⁵).
- A regra de keypoints ganha só +0,030 (0,010 a 0,051).
- A precisão para deitados sobe de 0,696 (regra) para 0,893 (MLP).

Efeito do limiar:
- Em τ = 0,25 o MLP chega a 0,863.
- Subir de 0,25 para 0,40 aumenta as pessoas sem caixa de 137 para 176 com o detector, e de 103 para 133 com o modelo de pose.

**Latência em CPU** (VM compartilhada na nuvem, 2 threads, mediana por imagem):

| Pipeline | Mediana | FPS na mediana |
|---|---:|---:|
| YOLO26n + regra | 18,2 ms | 55,1 |
| YOLO26n-pose + MLP | 20,2 ms | 49,5 |

O MLP custa 240 µs por pessoa, chamado uma pessoa de cada vez.

### 5.2 Reexecução e diferença entre runtimes

Os dados por pessoa da execução original não estavam mais disponíveis. Repetimos então o desenho em 9 de novembro com as anotações oficiais do POLAR. A regra em uso foi reproduzida exatamente: 176 pessoas sem caixa, macro-F1 de 0,652 e recall de deitados de 0,607. As tabelas por classe dessa reexecução são as Tabelas S1 e S2 do suplemento.

A regra de keypoints saiu acima do original (0,707 contra 0,683). Não foi registrado como o original tratava joelhos com baixa confiança.

**MLX contra Ultralytics.** Os números acima vêm do Ultralytics [8] em PyTorch, não do runtime MLX do demonstrador. Nas mesmas 2.655 pessoas, com τ = 0,40:

| Medida | Ultralytics | MLX |
|---|---:|---:|
| Pessoas sem caixa | 176 | 199 |
| Macro-F1 | 0,652 | 0,645 |
| Recall de deitados | 0,607 | 0,578 |

A diferença pareada de macro-F1 é de −0,006 (−0,013 a 0,000; McNemar exato p = 0,048). As tabelas podem, portanto, superestimar um pouco o demonstrador. A causa não foi investigada.

### 5.3 Cabeça de postura em uma passada

**Escolha, só na validação** (cinco sementes):

| Variante | Parâmetros | Macro-F1 na validação |
|---|---:|---:|
| `blueprint`: P5, média global, como no blueprint | 99.204 | 82,13% ± 0,58 |
| `multiscale`: P3+P4+P5, mantendo a grade 7×7 | 215.716 | 84,88% ± 0,68 |
| `multiscale_geometry`: igual, mais forma e tamanho da caixa | 215.972 | **85,45% ± 0,32** (escolhida) |
| Classificador de recortes, referência | 1.001.380 | 78,02% ± 0,32 |

Manter a grade espacial dos três níveis rendeu cerca de 3 pontos. A geometria somou 0,6, dentro do ruído entre sementes.

**Teste, caixas anotadas** (1.200 pessoas, cinco sementes):

| Medida | Cabeça | Recortes |
|---|---:|---:|
| Macro-F1 | **82,67% ± 0,62** | 77,16% ± 0,64 |
| F1 deitado | 90,4% | 87,8% |
| F1 sentado | 81,0% | 74,3% |
| F1 de pé | 83,3% | 78,2% |
| F1 outro | 76,0% | 68,4% |
| Erro de calibração esperado | 3,44% | 4,43% |

A diferença é de +5,51 pontos (3,35 a 7,63).

**Teste, caixas do detector** (τ = 0,40, quem fica sem caixa conta como erro):
- O YOLO26n achou 92,9% das 1.200 pessoas, mas só 80,0% das deitadas, contra 97,7% das que estavam de pé.
- O macro-F1 foi de 79,20% para a cabeça e 75,02% para os recortes.
- O F1 de deitados não melhorou: 78,1% contra 78,4%.
- O ganho geral veio das outras classes.

**É o cenário de fundo?** Para testar, cobrimos de cinza partes das imagens de teste, sem retreinar. Os testes foram feitos depois da escolha.
- **Só a pessoa visível:** 80,61%.
- **Só o fundo visível:** 29,46%, com o acaso perto de 25%.

Quase todo o sinal vem da pessoa, e o fundo explica cerca de 2 pontos.

**Latência no Apple M4** (mediana; não inclui captura nem desenho):

| Pessoas no quadro | Cabeça sobre as features | Recortes, Core ML CPU |
|---:|---:|---:|
| 1 | 0,72 ms | 1,91 ms |
| 5 | 1,14 ms | 4,58 ms |
| 10 | 1,88 ms | 8,41 ms |
| 20 | 3,41 ms | 16,17 ms |

### 5.4 Pessoas no chão

| Medida | U40 | U15 | R30 | FT10 |
|---|---:|---:|---:|---:|
| Passadas por quadro | 1 | 1 | 3 | 1 |
| ***E-FPDS, 973 quadros*** | | | | |
| Recall de caídos (391) | 0,550 | 0,662 | **0,916** | 0,848 ± 0,001 |
| Recall de não caídos (830) | 0,890 | 0,941 | 0,952 | 0,912 ± 0,016 |
| Caixas sem par por imagem | 0,050 | 0,180 | 0,080 | 0,160 ± 0,034 |
| F1 de caídos, cabeça | 0,670 | 0,754 | 0,863 | 0,876 |
| F1 de caídos, regra | 0,680 | 0,765 | 0,892 | 0,890 |
| ***POLAR, 7.049 pessoas*** | | | | |
| Recall de deitados (674) | 0,801 | — | 0,895 | **0,925** ± 0,004 |
| Recall de outras classes | 0,959–0,977 | — | 0,965–0,980 | 0,981–0,991 |
| Caixas sem par por imagem | 0,062 | — | 0,153 | 0,114 ± 0,004 |
| ***Apple M4, detecção + cabeça*** | | | | |
| Mediana (p95), ms por quadro | 8,2 (8,4) | — | 25,4 (25,7) | 8,3 (8,5) |

FT10 mostra a média ± desvio de três sementes do detector. U15 foi escolhida na validação do E-FPDS e não rodou no teste do POLAR.

**O detector é o primeiro limite.**
- No POLAR, U40 perdeu 134 das 674 pessoas deitadas:
  - 74 tinham caixa abaixo do limiar;
  - 28 tinham caixa cobrindo só parte do corpo;
  - 26 estavam cobertas por caixa de outra classe, quase sempre "cama";
  - 6 não tinham nada perto.
- Com câmera baixa a falha é maior: no E-FPDS, U40 achou só 0,550 dos caídos.

**Girar a imagem recupera a maioria.**
- No E-FPDS, R30 subiu o recall de caídos em +0,366 (0,321 a 0,415) e ganhou nas cinco partes do teste.
- No POLAR, o recall de deitados subiu +0,093 (0,068 a 0,120), sem perda em nenhuma outra classe.

**Baixar o limiar não resolve.** Na validação do E-FPDS, ir de 0,40 para 0,30 rendeu +0,055 de recall de caídos. Girar a imagem a 0,30 rendeu mais +0,335. U15, a opção de uma passada escolhida na validação, chegou a 0,662 no teste, com 0,180 caixas sem par por imagem.

**Ajustar a cabeça de detecção devolve a passada única.** Na validação, a cabeça treinada com POLAR e E-FPDS foi escolhida com nota 0,891, contra 0,865 de R30. Ela passou nos dois critérios de corte e dispensou o treino da rede inteira. A versão treinada só com POLAR teve nota 0,816.

No teste, FT10 achou 0,848 dos caídos e 0,925 dos deitados do POLAR. Comparado com R30:
- perdeu −0,067 (−0,105 a −0,030) no E-FPDS;
- ganhou +0,031 (0,012 a 0,050) no POLAR.

A perda no E-FPDS vem quase toda da parte 4:

| Parte | Caídos | U40 | R30 | FT10 |
|---:|---:|---:|---:|---:|
| 4 | 104 | 0,529 | 1,000 | 0,657 |
| 5 | 49 | 0,449 | 0,857 | 0,823 |
| 6 | 42 | 0,690 | 1,000 | 1,000 |
| 7 | 15 | 0,600 | 0,867 | 0,956 |
| 8 | 181 | 0,552 | 0,867 | 0,921 |

Na parte 4, FT10 achou 36 caídos a menos que R30. Nas outras partes juntas, achou cerca de 9 a mais. Não investigamos por que a parte 4 é difícil para uma passada só.

### 5.5 Caixas falsas

Caixas de pessoa por imagem no AIDER (sem rótulos de pessoas, então é um teto para as caixas falsas):

| Cena | Imagens | U40 | R30 | FT10 |
|---|---:|---:|---:|---:|
| Prédio desabado | 511 | 0,117 | 0,233 | 0,479 |
| Incêndio | 521 | 0,015 | 0,094 | **0,479** |
| Área alagada | 526 | 0,019 | 0,086 | 0,094 |
| Normal | 4.390 | 0,069 | 0,139 | 0,246 |
| Acidente de trânsito | 485 | 0,565 | 0,932 | 1,236 |
| Todas | 6.433 | 0,102 | 0,198 | 0,346 ± 0,030 |

O autor contou à mão 48 caixas de FT10 sorteadas: 20 eram pessoas e 28 não eram. Das 7 caixas em cenas de incêndio, 5 eram chamas. No E-FPDS, FT10 desenhou o dobro de caixas sem par de R30 (0,160 contra 0,080).

### 5.6 Pessoas pequenas

No C2A, a pessoa mediana tem cerca de 21 pixels na entrada do detector. O recall foi de 0,054 com U40 e 0,079 com R30, igual para todas as posturas. Nenhuma das opções resolve pessoas desse tamanho.

### 5.7 Postura nas novas caixas

Cabeça de postura no POLAR, por caixa:

| Caixas | Macro-F1 | F1 de deitados |
|---|---:|---:|
| U40 | 0,792 | 0,781 |
| R30 | 0,808 | 0,839 |
| FT10 | 0,815 | 0,862 |

No E-FPDS, que é binário, a regra da proporção continuou à frente da cabeça:
- Nas caixas de FT10, 0,890 contra 0,876.
- Nas caixas anotadas, 0,925 contra 0,896, uma diferença de −0,029 (−0,046 a −0,013).

### 5.8 Classificadores de keypoints fora do POLAR

**O reajuste confere com o original.** Os classificadores originais não tinham sido salvos, então foram reajustados. Nas três classes do POLAR, o MLP reajustado chegou a 0,851, contra 0,853 do original. O critério de conferência foi fixado antes.

**E-FPDS** (lado a lado, nas mesmas caixas; classificadores treinados só no POLAR):

| Caixas | Passadas | Recall caídos | Recall não caídos | MLP | Regra da proporção | Cabeça |
|---|---:|---:|---:|---:|---:|---:|
| YOLO26n-pose, τ = 0,40 | 1 | 0,729 | 0,600 | 0,749 | **0,795** | — |
| YOLO26n-pose, τ = 0,25 | 1 | 0,798 | 0,640 | 0,801 | **0,837** | — |
| U40 | 1 | 0,550 | 0,890 | — | 0,680 | 0,670 |
| R30 | 3 | 0,916 | 0,952 | — | 0,892 | 0,863 |
| FT10 | 1 | 0,848 | 0,912 | — | 0,890 | 0,876 |

As colunas MLP, Regra da proporção e Cabeça mostram o F1 de caídos.

- **A regra vence nas mesmas caixas.** Com τ = 0,40, o MLP fica −0,046 (−0,065 a −0,029) atrás da regra.
- **O modelo de pose perde outras pessoas.**
  - Acha mais caídos que U40: +0,179 (0,127 a 0,231).
  - Acha bem menos não caídos: −0,290 (−0,329 a −0,251).
  - Na parte 5, que tem 704 das 830 pessoas não caídas, achou 0,570 contra 0,928 de U40.
  - As que ele perdeu tinham altura mediana de 0,142 do quadro, contra 0,375 das encontradas. O autor conferiu nove delas: eram pessoas em pé no fundo de um corredor.

### 5.9 Professor de keypoints para a cabeça de postura

**Protocolo.** O blueprint propõe *privileged learning*, que tem raiz na destilação de conhecimento [19, 20]. A ideia é que um modelo que vê keypoints dê alvos suaves à cabeça durante o treino e seja removido depois.
- **Professor:** o MLP de quatro classes da Seção 3.4 sobre o YOLO26n-pose, média de cinco sementes.
- **Alvos:** para as pessoas do treino, vêm de validação cruzada em cinco partes, então cada pessoa recebe a previsão de modelos que não a viram.
- **Perda:** a entropia cruzada original mais α·T²·KL(professor ‖ aluno).
- **Variantes:** quatro, com α ∈ {0,5; 1} e T ∈ {1; 3}.
- **Escolha e teste:** a escolha foi congelada na validação, com o hash SHA-256 do protocolo. O teste foi aberto uma vez.

**O professor é mais fraco que o aluno.**

| Professor | Valor |
|---|---:|
| Pessoas de treino com alvo | 4.603 de 4.800 |
| Macro-F1 nos próprios alvos (fora da parte) | 80,1% |
| Macro-F1 na validação, quem fica sem caixa conta como erro | 79,5% |
| Macro-F1 da cabeça na validação | 85,5% |

**Validação.** Quanto mais peso o professor teve, pior ficou a cabeça.

| Variante | Macro-F1 na validação |
|---|---:|
| Cabeça existente (α = 0) | 85,45% ± 0,32 |
| **α = 0,5, T = 1, escolhida** | **85,24% ± 0,55** |
| α = 0,5, T = 3 | 84,76% ± 0,35 |
| α = 1, T = 1 | 84,96% ± 0,63 |
| α = 1, T = 3 | 83,90% ± 0,64 |

Retreinada com α = 0 pelo código novo, a cabeça reproduziu os pesos da existente bit a bit nas cinco sementes.

**Teste:**

| Medida | Cabeça existente | Com professor | Diferença (IC 95%) |
|---|---:|---:|---:|
| POLAR, caixas anotadas, macro-F1 (primária) | 82,67% | 82,92% | +0,25 (−0,66 a 1,15) |
| POLAR, caixas a 0,40, macro-F1 | 79,20% | 80,22% | +1,01 (0,08 a 1,97) |
| E-FPDS, caixas anotadas, F1 de caídos | 89,58% | 89,05% | −0,53 (−1,33 a 0,22) |
| E-FPDS, caixas a 0,40, F1 de caídos | 66,97% | 66,82% | −0,15 (−0,81 a 0,49) |

A medida primária não mudou. A única que se moveu tem um intervalo que mal exclui zero, e foram quatro comparações sem correção, então é uma evidência fraca. Nas caixas anotadas, o F1 de deitados caiu de 90,4% para 89,7%. O professor HRNet-W32 do blueprint não foi testado.

## 6. Discussão

**No POLAR, o teto da regra é geométrico.** Nas caixas anotadas a regra mal melhora em relação às caixas do detector (0,667 contra 0,652). Reajustar os cortes ajuda os sentados, mas custa os que estão de pé. Um número só, a proporção, não separa sentado de em pé, como a geometria da Seção 3.3 já previa.

**No POLAR, keypoints só rendem quando aprendidos.** A regra fixa de keypoints fica perto da proporção. Os mesmos keypoints num classificador pequeno ganham 0,20 de macro-F1.

**Para pessoas no chão, a detecção vem primeiro.** As fotos do POLAR escondem o problema. Com câmera baixa, o detector perdeu quase metade dos caídos, e nenhum modelo de postura recupera uma pessoa sem caixa. Testamos só o YOLO26n, mas a falha não depende de nenhum modelo nosso para aparecer. Quem usa detectores treinados no COCO deveria medir isso. O modelo de pose também não é o mesmo detector com keypoints a mais: muda quem fica de fora.

**Uma passada ou três.** Baixar o limiar troca caixas falsas por uma parte pequena do ganho. FT10 mantém o orçamento do detector em uso e ganhou de R30 no POLAR. R30 achou mais caídos no E-FPDS. O ajuste é uma alternativa de tempo real à rotação, não um substituto que a supere.

**As caixas falsas são o preço.** Para um auxílio de atenção, uma caixa numa chama compete com uma caixa numa pessoa. Por isso as duas opções ficam desligadas por padrão até que as caixas falsas sejam medidas em vídeo de desastre filmado do chão.

**Uma regra simples ainda funciona para caído contra não caído.** No E-FPDS a regra de zero parâmetros venceu a cabeça e o MLP, cada um nas mesmas caixas. Ali os caídos são quase sempre caixas largas e os demais, caixas altas. Os modelos aprendidos foram treinados com fotos do POLAR, nenhum com câmera baixa, então isso não mostra que keypoints não carregam informação sobre uma queda.

**Um professor precisa saber mais que o aluno.** O MLP de keypoints acerta menos que a cabeça, então tinha pouco a ensinar. Isso não descarta um professor mais forte, mas reforça que o gargalo está na detecção: com a caixa anotada, a cabeça já acerta 90% dos deitados.

## 7. Situação das hipóteses do blueprint

| Hipótese | O que foi testado | Situação |
|---|---|---|
| H1: o modelo de uma passada supera os baselines | 4 classes no POLAR. A cabeça supera recortes (+5,5 pontos) e a regra. No E-FPDS binário, a regra vence a cabeça. O professor de keypoints não ajudou. | Parcial. Faltam as 7 classes, os 6 baselines e um dataset de triagem. |
| H2: a prioridade temporal acrescenta informação clínica | O rastreamento existe no demonstrador (`--track`), sem suavização. Não foi avaliado. | Não testada |
| H3: tempo real em hardware de campo | Apple M4: 8,3 ms por quadro (detecção + cabeça). CPU na nuvem: cerca de 18–20 ms. | Parcial. Sem iPhone, Jetson ou Vision Pro, sem carga sustentada e sem medidas térmicas. |
| H4: o mapa melhora a triagem do socorrista | — | Não testada. Exige estudo com socorristas. |
| H5: a postura é o sinal visual mais forte | — | Não testada. Exige gabarito START feito por profissional. |

## 8. Limitações

1. **Dados.** O POLAR mostra posturas do dia a dia, não vítimas, escombros, fumaça ou pouca luz. Nenhum dado aqui mostra vítimas reais nem cenas de desastre filmadas do chão.
2. **Estudo de postura.** Os classificadores de keypoints da Seção 5.1 foram validados por validação cruzada dentro do teste do POLAR, porque o espelho usado não trazia rótulos de treino. Imagens quase duplicadas entre partes podem ter inflado o resultado.
3. **Runtime.** A acurácia das Seções 5.1 e 5.8 foi medida em Ultralytics/PyTorch, e o MLX acha um pouco menos pessoas (Seção 5.2).
4. **E-FPDS.** É quase todo em ambientes internos, com poucos atores e quadros correlacionados. O resultado de FT10 nele não é independente do treino, porque FT10 treinou na parte de treino do E-FPDS, e salas e talvez atores se repetem entre as partes.
5. **Teste reusado.** O teste do E-FPDS foi usado em vários estudos. Nenhuma escolha veio dele, mas ele já não é um teste virgem.
6. **Rotação no treino.** As imagens giradas têm a gravidade apontando para o lado, o que não acontece em quadros reais.
7. **Caixas falsas.** O AIDER não tem rótulos de pessoas, e a contagem de caixas é uma contagem rápida do autor.
8. **Latência.** Não houve medida em iPhone, Jetson ou sob carga sustentada. A figura de ponta a ponta no M4 (cerca de 16 FPS em 720p) vem de uma única sessão.
9. **Sem ajuste fino de hiperparâmetros**, e sem estudo com usuários.

## 9. Próximos passos (plano, não testado)

**Rotação distribuída no tempo.** Hoje a rotação é o melhor resultado medido, mas custa três passadas. Uma vítima no chão quase não se mexe. Dá para alternar o ângulo de um quadro para o outro (normal, 90°, normal, 270°) e juntar as caixas pelo rastreador.
- **Pergunta:** isso mantém o recall de R30 com uma passada por quadro?
- **O que precisa:** nenhum dado novo nem treino, só sequências de quadros.

**Um teste independente.** Nenhum ganho daqui foi confirmado fora dos dados de treino. O VFP290K [21] tem 294.713 quadros de pessoas caídas, de 178 vídeos gravados em 49 lugares, sob licença GPL-3.0. O acesso é por pedido. Separado por lugar, ele serviria de teste e de treino.

**Retreinar a detecção com dados variados.** Fontes possíveis:
- o VFP290K, separado por lugar;
- o VWFP [22], com imagens sintéticas de um jogo comercial e licença ainda a confirmar;
- imagens de fogo verificadas como sem ninguém, como negativos difíceis.

Uma imagem com pessoa não marcada ensinaria o modelo a ignorar gente perto do fogo. Como a cabeça de postura retreina em segundos depois que as features são extraídas de novo, dá para descongelar mais do que só a cabeça de detecção.

**Para um paper de alto impacto:**
- **Dataset próprio:** simulados com atores e maquiagem de trauma, filmados com câmera de mão, com consentimento e aprovação ética.
- **Parceiro clínico como coautor.**
- **Comparação com a triagem feita por socorristas** no mesmo simulado.

Isso abriria H2, H4 e H5. Os dados do DARPA Triage Challenge [23] são restritos aos participantes.

## 10. Conclusão

**Postura no POLAR.** Rodar um auxílio de atenção por postura em tempo real, no aparelho e sem rede é viável em hardware de consumo. No POLAR, a regra da proporção em uso é limitada pela geometria da caixa. Um classificador pequeno sobre keypoints sobe o macro-F1 de 0,652 para 0,853, mas esse ganho não se transferiu para caído contra não caído no E-FPDS. Uma cabeça que lê as features do detector supera um classificador de recortes por 5,5 pontos, e um professor de keypoints não a melhorou.

**Pessoas no chão.** O primeiro limite é a detecção: no limiar em uso, o YOLO26n achou 0,550 dos caídos no E-FPDS.
- A rotação recupera 0,916 com três passadas.
- Um ajuste da cabeça de detecção recupera 0,848 com uma passada, 8,3 ms num Apple M4, mas com mais caixas falsas, inclusive em chamas.

**O que falta para validade em campo:**
- um dataset próprio de incidentes com múltiplas vítimas;
- medidas de caixas falsas em vídeo de desastre filmado do chão;
- testes em hardware embarcado;
- um estudo com socorristas.

---

## Declarações

**Financiamento.** Nenhum.

**Conflitos de interesse.** Nenhum.

**Ética.** Só foram usados conjuntos públicos já existentes; nenhum dado novo de pessoas foi coletado.

**Dados.** O POLAR (doi:10.17632/hvnsh7rwz7.1, CC BY 4.0), o E-FPDS, o AIDER e o C2A são públicos e não são redistribuídos. As previsões por pessoa da reexecução da Seção 5.2, sem imagens nem rótulos do POLAR, estão num pacote preparado para o Harvard Dataverse, com acesso restrito. O pacote ainda não foi depositado.

**Código.** Fica num repositório privado, disponível a pedido, sob a licença AGPL-3.0-only. Essa é a licença do YOLO26-MLX e do Ultralytics, dos quais o código depende. Os pesos do detector ajustado derivam de pesos AGPL e do E-FPDS, e não são distribuídos.

**Uso de IA generativa.** O estudo da Seção 5.1 foi especificado pelo autor, com Codex, ChatGPT e Claude ajudando a escrever e rodar os scripts. Os estudos das Seções 5.2 a 5.9 foram feitos com o Claude Code rodando o Claude Opus 5.5 (Anthropic), entre 6 e 13 de novembro de 2026. O assistente redigiu os protocolos, escreveu e rodou o código, fez as análises e redigiu os relatórios. O autor escolheu os estudos e leu cada protocolo, código, relatório e número antes de aprovar. A contagem de caixas da Seção 5.5 e a conferência das pessoas perdidas da Seção 5.8 são do autor. Este texto em Markdown foi redigido pelo assistente em 16 de novembro de 2026 a partir dos relatórios do repositório. Nenhuma ferramenta de IA é listada como autora.

**Contribuição.** I.E. é o único autor: concepção, implementação, avaliação e escrita, com o apoio de IA descrito acima.

---

## Referências

1. Lerner, E.B. et al. Mass casualty triage: an evaluation of the data and development of a proposed national guideline. *Disaster Med. Public Health Prep.* 2(S1):S25–S34 (2008). doi:10.1097/DMP.0b013e318182194e
2. Benson, M., Koenig, K.L., Schultz, C.H. Disaster triage: START, then SAVE. *Prehosp. Disaster Med.* 11(2):117–124 (1996). doi:10.1017/S1049023X0004276X
3. SALT mass casualty triage. *Disaster Med. Public Health Prep.* 2(4):245–246 (2008). doi:10.1097/DMP.0b013e31818d191e
4. Sapkota, R. et al. YOLO26: key architectural enhancements and performance benchmarking for real-time object detection. arXiv:2509.25164 (2025)
5. webAI. YOLO26-MLX. https://github.com/thewebAI/yolo-mlx (2026)
6. Ultralytics. YOLO26 documentation. https://docs.ultralytics.com/models/yolo26 (2026)
7. Apple Machine Learning Research. MLX. https://github.com/ml-explore/mlx (2023)
8. Jocher, G. et al. Ultralytics YOLO. https://github.com/ultralytics/ultralytics (software)
9. Pedregosa, F. et al. Scikit-learn: machine learning in Python. *J. Mach. Learn. Res.* 12:2825–2830 (2011)
10. Lu, J. et al. Unmanned aerial vehicle based intelligent triage system in mass-casualty incidents using 5G and artificial intelligence. *World J. Emerg. Med.* 14(4):273 (2023). doi:10.5847/wjem.j.1920-8642.2023.066
11. Mösch, L. et al. Automated unmanned aerial system for camera-based semi-automatic triage categorization in mass casualty incidents. *Drones* 8(10):589 (2024). doi:10.3390/drones8100589
12. Iazzi, A., Rziza, M., Oulad Haj Thami, R. Fall detection system-based posture-recognition for indoor environments. *J. Imaging* 7(3):42 (2021). doi:10.3390/jimaging7030042
13. Chen, W. et al. Fall detection based on key points of human-skeleton using OpenPose. *Symmetry* 12(5):744 (2020). doi:10.3390/sym12050744
14. Sun, K., Xiao, B., Liu, D., Wang, J. Deep high-resolution representation learning for human pose estimation. *Proc. IEEE CVPR* (2019)
15. Maldonado-Bascón, S. et al. Fallen people detection capabilities using assistive robot. *Electronics* 8(9):915 (2019). doi:10.3390/electronics8090915
16. Ma, W., Liang, S. POLAR: Posture-level Action Recognition Dataset. Mendeley Data V1 (2021). doi:10.17632/hvnsh7rwz7.1
17. Kyrkou, C., Theocharides, T. EmergencyNet: efficient aerial image classification for drone-based emergency monitoring. *IEEE J-STARS* 13:1687–1699 (2020). doi:10.1109/JSTARS.2020.2969809
18. Nihal, R.A. et al. UAV-enhanced combination to application: comprehensive analysis and benchmarking of a human detection dataset for disaster scenarios. *Proc. ICPR* (2024). arXiv:2408.04922
19. Vapnik, V., Vashist, A. A new learning paradigm: learning using privileged information. *Neural Networks* 22(5–6):544–557 (2009)
20. Hinton, G., Vinyals, O., Dean, J. Distilling the knowledge in a neural network. arXiv:1503.02531 (2015)
21. An, J. et al. VFP290K: a large-scale benchmark dataset for vision-based fallen person detection. *NeurIPS Datasets and Benchmarks* (2021). https://datasets-benchmarks-proceedings.neurips.cc/paper/2021/hash/812b4ba287f5ee0bc9d43bbf5bbe87fb-Abstract-round2.html
22. VWFP: synthetic fallen-person dataset. Zenodo record 6394684. https://zenodo.org/records/6394684
23. DARPA Triage Challenge, BAA amendment 1 (2025). https://www.darpa.mil/sites/default/files/attachment/2025-09/darpa-dtc-baa-amendment1.pdf

---

## Apêndice A: onde está a evidência

Os caminhos são relativos à raiz do repositório.

| Seção | Relatório | Dados |
|---|---|---|
| 5.1–5.2 | [`paper/jrtip-v6/`](jrtip-v6/) (manuscrito e suplemento) | `research/keypoints/supplementary-tables.json` |
| 5.3 | [`docs/POSTURE_HEAD_RESULT_EN.md`](../docs/POSTURE_HEAD_RESULT_EN.md) | `research/posture-head/` |
| 5.4–5.7 | [`docs/EXTERNAL_VALIDATION_RESULT_EN.md`](../docs/EXTERNAL_VALIDATION_RESULT_EN.md), [`docs/LYING_DETECTION_RESULT_EN.md`](../docs/LYING_DETECTION_RESULT_EN.md), [`docs/LYING_DETECTOR_RESULT_EN.md`](../docs/LYING_DETECTOR_RESULT_EN.md) | `research/external-validation/`, `research/lying-detection/`, `research/lying-detector/` |
| 5.8 | [`docs/KEYPOINT_FPDS_RESULT_EN.md`](../docs/KEYPOINT_FPDS_RESULT_EN.md) | `research/keypoints/` |
| 5.9 | [`docs/PRIVILEGED_HEAD_RESULT_EN.md`](../docs/PRIVILEGED_HEAD_RESULT_EN.md) | `research/privileged-head/` |
| Licença | [`docs/ARCHITECTURE_DECISIONS.md`](../docs/ARCHITECTURE_DECISIONS.md) (ADR-006b) | — |
