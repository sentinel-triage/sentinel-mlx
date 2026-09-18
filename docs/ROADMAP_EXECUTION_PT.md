# Execução por etapas — SENTINEL

Atualizado em 18/09/2026. Documento de referência: roadmap fornecido pela Lexi.
Prioridade de hardware confirmada: iPhone 16 Pro e 17 Pro.

## Entregas e próximos passos

| Etapa | Status | Evidência / dependência |
|---|---|---|
| Entrega anterior: pesquisa pública e piloto de sangue | Concluída como experimento | [Relatório](TRAINING_RESULT_PT.md), `research/blood-pilot/`, pesos na release de pesquisa |
| Fase 0: IDs e tempo observado com ByteTrack | Implementado; testes simulados passaram | [Verificação e limites](TEMPORAL_TRACKING_PT.md); câmera física pendente |
| Fase 0: pipeline de postura com dados proxy | Piloto MobileNet treinado; validação concluída, teste final em execução | [Dados e limitações](POSTURE_DATA_REVIEW_PT.md), `training/posture/`, `research/posture-pilot/`; head compartilhado YOLO pendente |
| Fase 0: HRNet/ViTPose e baselines de postura | Pendente | Não há métricas produzidas ainda |
| Preprint | Pendente de revisão dos autores | Corrigir discrepâncias entre texto, código e medições antes de submissão |
| Fase 1: dataset de simulação | Pendente | Coleta, permissões e revisão institucional aplicável |
| Fase 2: SENTINEL-Net e ablações | Pendente | Dados de postura e hipóteses testáveis |
| Fase 3: iPhone | Exportação de sangue feita; app e teste físico pendentes | Core ML W8; não há FPS de iPhone medido |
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
