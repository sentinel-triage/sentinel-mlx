# Execução por etapas — SENTINEL

Atualizado em 01/12/2026. Documento de referência: roadmap fornecido pela Lexi.
Prioridade de hardware confirmada: iPhone 16 Pro e 17 Pro.

## Entregas e próximos passos

| Etapa | Status | Evidência / dependência |
|---|---|---|
| Entrega anterior: pesquisa pública e piloto de sangue | Concluída como experimento | [Relatório](TRAINING_RESULT_PT.md), `research/blood-pilot/`, pesos na release de pesquisa |
| Fase 0: IDs e tempo observado com ByteTrack | Implementado; testes simulados passaram | [Verificação e limites](TEMPORAL_TRACKING_PT.md); câmera física pendente |
| Fase 0: pipeline de postura com dados proxy | Piloto MobileNet treinado, exportado e avaliado no teste reservado | [Resultados](POSTURE_RESULT_EN.md), `training/posture/`, `research/posture-pilot/` |
| Fase 0: head de postura compartilhado com o YOLO | Head MLX de 4 classes treinado com backbone congelado e avaliado no teste reservado; integrado à demo por `--posture-head` | [Resultados](POSTURE_HEAD_RESULT_EN.md), `training/posture_head/`, `research/posture-head/`; 7 classes, fine-tuning, privileged learning e iPhone pendentes |
| Fase 0: detecção de pessoas deitadas | Passes em imagem girada elevam a recall de 80,1% para 89,5% no teste, sem treino; adicionam caixas duplicadas e custam 3 passes | [Resultados](LYING_DETECTION_RESULT_EN.md), `training/lying_detection/`, `research/lying-detection/`; falsos positivos em cenas sem pessoas pendentes |
| Fase 0: validação fora do POLAR | E-FPDS, AIDER e C2A rodados com modelos congelados: o detector atual acha 55,0% das pessoas caídas e o `R30` 91,6%; quase todo o ganho vem da rotação, e o melhor limiar de um passe só chega a 66,2%; o `R30` adiciona caixas falsas em fogo e destroços; a regra de proporção supera a head em caído contra não caído | [Resultados](EXTERNAL_VALIDATION_RESULT_EN.md), `training/external_validation/`, `research/external-validation/`; dados de desastre vistos da câmera do socorrista pendentes |
| Fase 0: detector ajustado para pessoas deitadas | Só a cabeça de detecção treinada em POLAR e E-FPDS, um passe a 0,10, três sementes: no teste acha 84,8% das pessoas caídas (`U40` 55,0%, `R30` 91,6%) e 92,5% das deitadas no POLAR (`R30` 89,5%), em 8,3 ms contra 25,4 ms; dobra as caixas sem pessoa no E-FPDS e erra em chamas no AIDER; desligado por padrão, pesos ficam locais | [Resultados](LYING_DETECTOR_RESULT_EN.md), `training/lying_detector/`, `research/lying-detector/` |
| Fase 0: classificadores de keypoints no E-FPDS | MLP do primeiro estudo retreinado no POLAR, porque o original não foi salvo; reproduziu o macro F1 do manuscrito (0,851 contra 0,853). No teste do E-FPDS perde para a regra de proporção nas mesmas caixas (F1 de caídos 74,9% contra 79,5% a 0,40); o modelo de pose acha 72,9% dos caídos (`U40` 55,0%) e 60,0% dos demais (`U40` 89,0%), e fica atrás de `R30` e do detector ajustado | [Resultados](KEYPOINT_FPDS_RESULT_EN.md), `training/keypoints/`, `research/keypoints/` |
| Fase 0: professor de keypoints para o head | O MLP de keypoints como professor (o "privileged learning" do blueprint) não melhorou o head: no teste do POLAR o macro F1 foi de 82,67% para 82,92% (+0,25, intervalo −0,66 a 1,15), e o F1 de caídos no E-FPDS não mudou. O professor acerta menos que o head (79,5% contra 85,5% na validação). A demo mantém o head atual | [Resultados](PRIVILEGED_HEAD_RESULT_EN.md), `training/privileged_head/`, `research/privileged-head/` |
| Fase 0: HRNet/ViTPose e baselines de postura | Pendente | Não há métricas produzidas ainda; o professor HRNet do blueprint não foi testado |
| Preprint | Pendente de revisão dos autores | Corrigir discrepâncias entre texto, código e medições antes de submissão |
| Fase 1: benchmark de pessoas no chão (SENTINEL-Bench) | Montado e verificado localmente: identificadores de E-FPDS, POLAR e AIDER, oito baselines e avaliador só com numpy; os 72 valores do estudo foram reproduzidos exatamente. Não enviado ao Hugging Face | [Cartão](../sentinel-data/sentinel-bench/README.md), `training/datasets/`, `research/sentinel-bench/`; precisa da conta do autor no Hugging Face |
| Fase 1: dataset de simulação (SENTINEL-MCI) | Protocolo, termo de consentimento, esquema de anotação e ferramentas prontos; nada coletado | [Protocolo](../sentinel-data/sentinel-mci/PROTOCOL_PT.md); depende de CEP, parceiros, locais e avaliador START certificado |
| Fase 2: SENTINEL-Net e ablações | Pendente | Dados de postura e hipóteses testáveis |
| Fase 3: iPhone | Fonte do app SwiftUI implementada; compilação para simulador verificada no CI; teste físico adiado | Sangue W8 + postura FP32; núcleo Swift testado no Mac; não há FPS de iPhone medido |
| Fases 4–5: estudo e manuscrito | Pendentes | Participantes, protocolo, resultados reais |

## Como interpretar o roadmap

As alegações de “primeiro”, ausência de concorrentes, novidade arquitetural e
números comparativos do anexo são hipóteses a verificar, não resultados
estabelecidos. O estudo de usuários, requisitos editoriais e tamanho de amostra
precisam ser definidos com evidência e revisão apropriadas.

Tempo observado numa postura não é tempo desde o trauma e não determina
prioridade clínica. Postura e deslocamento serão dimensões separadas; “walking
wounded” não será usado como diagnóstico visual. A duração será interrompida
quando a observação se perder. Compras, contato com instituições e submissões
acadêmicas não foram feitos por constarem no documento.

## Acesso para Igor

Código e evidências serão publicados por commits/PRs identificados por etapa.
Pesos ficam em releases, com licença e resultados, sem imagens de vítimas.
O piloto de sangue não substitui o detector de pessoas nem completa o treinamento
de postura. O retreinamento local não superou a referência pública; o modelo
móvel selecionado é essa referência compactada, como registrado no relatório.


## Continuação — setembro de 2026

- **Sangue:** base ampliada de 2.048 para 4.096 imagens de treino. Os manifestos
  de validação e teste permanecem idênticos. Experimento 640 px / 8 épocas em
  andamento; até concluir e comparar, o modelo publicado continua selecionado.
- **Feridas:** piloto FUSeg treinado em 786 imagens e validado em 199. Ajuste fino
  elevou Dice de 58,65% para 64,70%, com 13.977 parâmetros. É localização de
  úlcera crônica; não classifica trauma nem cicatriz. [Relatório](WOUND_PILOT_EN.md).
- **Cicatrizes:** sem base adequada verificada e sem modelo treinado.
- **iPhone:** código nativo em `ios/`, modelos fixados por hash e CI de compilação
  preparado. Conversão de pixels, geometria e inferência verificadas no Mac;
  build iOS bloqueado por cobrança/limite do GitHub Actions. Aceitação em aparelho foi adiada.
- **Coleta e estudo:** protocolo e esquema de anotação em `research/field-protocol/`.
  Nenhum dado de campo, parecer institucional ou estudo foi inventado.
- **Testes reais:** adiados por orientação expressa da Lexi. As fases que dependem
  deles permanecem pendentes; simulação e bases públicas não encerram essa etapa.

O roadmap inteiro ainda não está concluído. Arquitetura compartilhada, comparação
HRNet/ViTPose, ablações, base de trauma/cicatrizes, estudo e manuscrito dependem
respectivamente de experimentos adicionais e das etapas de dados/validação.

- **Robustez artificial:** avaliação pareada em 100 imagens detectou queda de recall
  com desfoque. [Resultados](BLOOD_STRESS_EN.md); não é validação de desastre.
- **Release de feridas:** https://github.com/sentinel-triage/sentinel-mlx/releases/tag/wound-pilot-2026-09-30
