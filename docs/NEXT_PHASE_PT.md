# SENTINEL — treinamento para resgate e execução no iPhone

## Estado verificado em 15/09/2026

Repositório inspecionado: https://github.com/sentinel-triage/sentinel-mlx
Commit de origem: 76f4fae688325d538fcbdcc6b8cdbb8af4f5527d.

O código contém uma demonstração Python para Mac, detector de pessoas e uma regra
geométrica de postura. Não contém dataset, pesos especializados em trauma,
pipeline de treinamento, rastreamento entre quadros nem aplicativo iOS. Portanto,
“por quanto tempo a pessoa está caída” ainda não está implementado. A falha do
fine-tuning consta no registro de arquitetura; sem dados e logs não é possível
confirmar sua causa.

A cópia local troca T1/T2/T3 por estimativas LYING/SITTING/STANDING, usa cores sem
a associação vermelho/amarelo/verde de triagem e identifica a confiança como
confiança da detecção de pessoa. A heurística continua sendo limitada e não foi
melhorada por treinamento nesta etapa.

Decisões do usuário: iPhone primeiro; dataset ainda precisa ser montado.
O modelo exato do iPhone ainda precisa ser identificado para metas de desempenho.
Os anexos são referências: suas sugestões editoriais, compras e submissões não
são tarefas autorizadas nem requisitos comprovados da revista.

## 1. Objetivo e saídas do sistema

Apoiar a localização e observação de pessoas em resgates e catástrofes,
com funcionamento offline. Separar três camadas:

1. **Cena:** pessoas visíveis, postura estimada, movimento observado em vídeo,
   oclusão, qualidade da imagem e instante da última observação.
2. **Achados visuais:** região compatível com sangue ou lesão externa, região
   corporal e grau de confiança. Exigem modelo próprio e avaliação específica.
3. **Avaliação clínica:** registrada pelo socorrista; não deduzida da postura.

Ausência de sinal visível não significa ausência de lesão. Lesão pulmonar por
explosão pode ocorrer sem lesão externa óbvia, conforme o CDC. A interface deve
manter “avaliação clínica pendente” independentemente da postura. Não estimar
hemorragia interna, choque, volume sanguíneo perdido, prognóstico ou gravidade
apenas de pixels. Não confundir sangue presente com sangramento ativo.

O TCCC é referência para requisitos discutidos com profissionais habilitados;
START/SALT e TCCC têm contextos distintos e não devem virar um único classificador
visual. A experiência de profissionais de campo orienta cenários de teste, não substitui
um protocolo validado ou um painel de especialistas.

## 2. Base de dados: começar com um piloto de coleta

Montar um piloto pequeno, por exemplo 10–20 cenas independentes, para descobrir
falhas de anotação e captura antes de ampliar. Isso é uma proposta de engenharia,
não um tamanho suficiente para validação clínica. Usar simulações autorizadas com
atores, manequins e maquiagem de trauma; guardar separadamente dados reais,
simulados e sintéticos. Simulações não demonstram desempenho em trauma real.

Buscar parceria com centro de simulação, equipes de resgate e médicos de trauma.
Antes de captar pacientes reais, definir autorização de uso, proteção dos dados
e avaliação ética aplicável com a instituição. Não montar a base coletando vídeos
de vítimas nas redes sociais sem verificar origem e autorização.

### Captura e diversidade

- Câmera do iPhone alvo: plano amplo para localização e aproximação para lesões.
- Luz diurna, contraluz, baixa luz, poeira/fumaça de simulação controlada,
  chuva simulada, tremor, movimento, compressão, diferentes distâncias e ângulos.
- Pessoas parcialmente ocultas, uniformes e equipamentos, diferentes tons de
  pele, biotipos, roupas e fundos; múltiplas pessoas e socorristas.
- Pessoas saudáveis deitadas e vítimas simuladas em pé, para romper a associação
  postura = gravidade. Incluir pessoas sentadas sem lesão e pessoas sem sangue
  visível cuja ficha de simulação indica lesão interna.
- Negativos difíceis: roupa vermelha, tinta, lama, sombras, reflexos e manchas.
- Cena sem pessoas e cenas nas quais uma pessoa fica totalmente invisível.

Uma câmera RGB não vê através de paredes e não recupera informação inexistente
na escuridão ou oclusão total. Nesses casos, mostrar visibilidade insuficiente.
Avaliar câmera térmica como projeto separado, com acessório e dados próprios;
não prometer essa capacidade pela câmera comum do iPhone.

### Anotação proposta

| Grupo | Campos e regra |
|---|---|
| Origem | fonte, autorização, real/simulado/sintético, versão |
| Identificação | scene_id, session_id, subject_id pseudônimo, video_id, timestamp |
| Pessoa | caixa delimitadora, ID local da sequência, visibilidade e oclusão |
| Postura | em pé, sentado ereto, sentado curvado, deitado supino/prono/lateral, indeterminada |
| Movimento | parado, deslocando-se, transição, indeterminado; somente com sequência |
| Sangue aparente | observado, não observado em região avaliável, não avaliável; máscara/região |
| Lesão externa | região e aspecto visível; indeterminada quando insuficiente |
| Condições | luz, fumaça/poeira, distância ou escala em pixels, tremor, resolução |
| Revisão | anotadores, discordâncias, decisão final, versão do manual |

Uma pessoa pode ter múltiplos achados. Não colocar “sangue”, “sentado” e
“queimadura” como classes mutuamente exclusivas. “Walking wounded” mistura
movimento e diagnóstico; anotar essas dimensões separadamente.

Definir tipos de lesão com especialistas a partir do que realmente é visível:
ferida aberta aparente, alteração cutânea compatível com queimadura, perda
aparente de segmento corporal, por exemplo. Profundidade, mecanismo penetrante
ou fratura aberta não devem ser inferidos automaticamente quando não demonstráveis.
A ficha clínica ou de simulação fica separada das anotações visuais.

Dois anotadores devem revisar uma amostra estratificada; medir concordância por
classe e resolver divergências antes de ampliar a coleta. Registrar “não
avaliável” em vez de forçar rótulos negativos.

### Separação e qualidade

Separar treino/validação/teste por conjuntos de sessões, pessoas e locais, mantendo
todos os quadros relacionados no mesmo conjunto. Agrupar sessões conectadas por
participantes compartilhados. Manter cenários externos inteiramente reservados.
Detectar duplicatas e quase duplicatas. Congelar teste antes de ajustar modelos.
Os 5.000 exemplos do checklist são uma hipótese de planejamento, não garantia de
qualidade; dimensionar a expansão por diversidade, eventos raros e curvas de aprendizado.

## 3. Sequência de treinamento

**Etapa A — auditoria:** verificar formato de caixas e normalização, IDs de classe,
imagens sem rótulos, classes vazias, amostras duplicadas e correspondência entre
imagem e anotação. Renderizar rótulos sobre as imagens. Reproduzir a falha anterior
somente quando houver dataset, exportação, configuração e logs originais.

**Etapa B — teste mínimo:** fazer o modelo aprender um pequeno lote revisado.
Se não conseguir, depurar pipeline e função de perda antes de gastar com treino
completo. Loss baixa com mAP zero não identifica, sozinha, o problema.

**Etapa C — baselines:** avaliar detector de pessoas original e regra atual;
comparar com classificador leve de postura sobre recortes e alternativa com
pontos corporais. Evitar escolher uma arquitetura grande antes de medir no iPhone.

**Etapa D — achados:** treinar modelo separado de detecção/segmentação de sangue
aparente e lesões externas. Avaliar lesões pequenas no plano amplo: pode ser
necessário pedir aproximação para obter detalhe, sem inventar um resultado.
Combinar com postura somente na apresentação ao usuário.

**Etapa E — rastreamento:** medir trocas de identidade e perdas de acompanhamento.
“Tempo observado nessa postura” começa na primeira observação confiável; não é
“tempo desde a lesão”. Quando a pessoa sai da imagem, marcar última observação
em vez de apresentar uma caixa antiga como detecção atual.

**Etapa F — avaliação:** recall de pessoas por condição, falsos positivos por
minuto, precisão/recall por achado, F1 de postura, métricas de máscara quando
aplicável, calibração e frequência de abstenção. Medir o sistema completo,
incluindo pessoas que o primeiro detector perdeu. Reportar intervalos por cena,
erros por subgrupo e comparação com modelos simples. Nunca usar desempenho em
imagens simuladas como evidência de desempenho clínico real.

Antes de qualquer uso operacional, conduzir avaliação com socorristas em
simulações: pessoas não percebidas, tempo até localização, distração, falsa
tranquilização e uso incorreto dos alertas. Definir critérios com especialistas
antes de olhar o teste final.

## 4. iPhone: implementar e medir em paralelo à coleta

Caminho proposto: **câmera nativa (AVFoundation) → modelo Core ML → pós-processamento
→ sobreposição SwiftUI**, com pesos incluídos no aplicativo. Começar pelo detector
de pessoas; incorporar postura treinada e achados somente quando existirem.
O Python/OpenCV do Mac não vira aplicativo iOS sem reimplementação da captura e UI.

A documentação Ultralytics oferece exportação de checkpoints compatíveis para
Core ML. Os pesos MLX `.npz` atuais não devem ser tratados como `.pt` nem renomeados
para `.mlpackage`. Escolher um checkpoint de origem compatível, registrar sua
proveniência e validar a equivalência; isso pode exigir uma nova linha de treino.
Verificar as licenças dos pesos e dependências escolhidos, além da licença do app.

### Entregas verificáveis

1. Detector funcionando em imagem fixa no iPhone com modelo empacotado.
2. Câmera com orientação, espelhamento e transformação das caixas testados em
   retrato/paisagem, diferentes proporções e mudanças de enquadramento.
3. Contrato explícito de entrada/saída: tamanho, escala de pixels, classes,
   coordenadas, supressão de caixas duplicadas e limiares. Não presumir que toda
   exportação seja decodificada automaticamente pelo Vision.
4. Comparação das mesmas imagens entre modelo de treinamento e Core ML.
   Testar redução de precisão apenas depois de medir sua perda de qualidade.
5. Processamento serial limitado, descarte de quadros atrasados e marcação de
   resultados antigos; sem acumular fila enquanto a câmera continua capturando.
6. Modelo e recursos locais; permissão de câmera; sem upload ou download na
   operação de campo. Gravação desativada por padrão.
7. Teste contínuo por pelo menos 30 minutos no aparelho alvo: latência mediana e
   p95 de captura à tela, FPS sustentado, memória, bateria e estado térmico.
   Meta de protótipo a negociar: 10–15 FPS sustentados; ainda não medida.
8. Teste offline e auditoria de tráfego com interfaces ativas. Desligar Wi-Fi
   demonstra funcionamento offline, mas não prova ausência de tentativas de rede.

Neste ambiente, `xcodebuild` informa apenas Command Line Tools. Compilar,
assinar e instalar requer Xcode completo, configuração de assinatura e um iPhone
para teste. Não foi criado nem testado um aplicativo instalável nesta etapa.

## 5. Ordem do trabalho e dependências reais

| Marco | Resultado esperado | Dependência |
|---|---|---|
| 1 | Rótulos de postura sem categorias clínicas | Correção local incluída |
| 2 | Manual de anotação e piloto revisado | Parceiro de simulação e coleta |
| 3 | Detector básico no iPhone | Aparelho, Xcode, checkpoint exportável |
| 4 | Baselines treinados e teste reservado | Dados autorizados e anotados |
| 5 | Achados visuais e robustez avaliados | Exemplos suficientes por condição |
| 6 | App offline integrado e medido | Modelos exportados e teste físico |
| 7 | Estudo de utilidade com socorristas | Protocolo e revisão institucional |

Não há treinamento concluído nesta entrega: ainda não existem dados para isso.
O próximo insumo de maior valor é um piloto de cenas revisado por profissionais,
enquanto se prepara o ambiente iOS e identifica o aparelho alvo.

## Fontes consultadas

- Código e histórico de arquitetura: https://github.com/sentinel-triage/sentinel-mlx
- JTS / CoTCCC, portal de diretrizes: https://jts.health.mil/index.cfm/committees/cotccc/guidelines
- CDC, lesões por explosão: https://stacks.cdc.gov/view/cdc/21571
- CDC, lesão pulmonar sem lesão externa óbvia: https://www.cdc.gov/mmwr/preview/mmwrhtml/mm5429a5.htm
- Apple Core ML: https://developer.apple.com/documentation/coreml
- Apple, conversão PyTorch: https://apple.github.io/coremltools/docs-guides/source/convert-pytorch-workflow.html
- Ultralytics, exportação Core ML: https://docs.ultralytics.com/integrations/coreml/

As fontes técnicas orientam a implementação proposta; nenhum benchmark externo
é apresentado como medição do SENTINEL no iPhone.
