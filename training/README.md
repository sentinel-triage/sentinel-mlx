# Treinamento compacto — SENTINEL

## Estado

O piloto de sangue foi executado; veja `docs/TRAINING_RESULT_PT.md`. O piloto
separado de postura está em `training/posture/`, com evidências em
`research/posture-pilot/`. O pipeline genérico abaixo continua destinado a caixas
de detecção; não é o classificador de recortes de postura.

## Estratégia de precisão e leveza

1. Começar com YOLO26n para pessoas, treinado em cenários autorizados de resgate.
2. Comparar 640 e 480 pixels com o mesmo split e seed. Testar 320 somente se não
   perder pessoas distantes e achados pequenos. Reduzir resolução não reduz o
   número de parâmetros; reduz principalmente trabalho e memória intermediária.
3. Usar um modelo small como comparação somente se o nano falhar. Não adicionar
   complexidade antes de medir. Distilação fica para depois de termos um modelo
   professor comprovadamente melhor e uma implementação validada.
4. Exportar FP16 e INT8 como candidatos separados. Menor arquivo não garante
   menor latência: medir no iPhone 16 Pro e confirmar no 17 Pro.
5. Escolher o menor candidato que preserve recall e precisão por classe e nas
   condições difíceis. Sangue e feridas pequenas podem exigir recortes maiores.
   Não assumir que um único detector de pessoas aprenda esses achados.

Treinar achados visuais em dataset separado e com classes revisadas por
especialistas. Este script aceita caixas de detecção, não máscaras de segmentação,
classificação de postura por recortes, nem severidade clínica. Rótulos de triagem
não fazem parte da proposta. Cores de sangue são relevantes: desativamos mudanças
artificiais de matiz/saturação como ponto inicial; revisar demais aumentos no piloto.

## Manifesto

Copie manifest.template.json, mantenha nomes definitivos das classes e adicione
uma entrada por imagem. Caminhos relativos são resolvidos a partir do manifesto:

```json
{
  "image": "images/frame001.jpg",
  "label": "labels/frame001.txt",
  "split": "train",
  "scene_id": "scene-001",
  "session_id": "session-001",
  "subject_ids": ["actor-001"],
  "rights_reference": "authorization-001"
}
```

O arquivo de rótulos contém `class cx cy width height`, com coordenadas
normalizadas entre 0 e 1. Arquivo vazio é negativo explícito. Uma referência de
autorização preenchida é registro, não verificação jurídica automática.

Manter pessoa, sessão e cena em apenas um split. Cada classe precisa de exemplos
em treino, validação e teste. O auditor bloqueia duplicatas exatas, coordenadas
inválidas, falta de rótulos e vazamento por identificadores. Não detecta imagens
visualmente parecidas nem identificadores incorretos: revisar contatos visuais,
origem e anotações antes do treino. Imagens ainda precisam de revisão de
integridade/decodificação. Não usar quadros consecutivos como amostras independentes.

## Ambiente e execução

Em ambiente Python isolado, instalar PyTorch, Ultralytics com suporte a YOLO26 e
Core ML Tools em versões mutuamente compatíveis. Este pacote não fornece um
lockfile validado; o primeiro treinamento registra versões e `pip freeze`.
API de exportação usada: `quantize=16` / `quantize=8`, conforme documentação atual.
Não misturar esse ambiente com as dependências MLX da demonstração.

```sh
python training/pipeline.py audit /caminho/manifest.json
python training/pipeline.py train /caminho/manifest.json --dataset-out datasets/v1-n640 --name nano640 --imgsz 640
python training/pipeline.py train /caminho/manifest.json --dataset-out datasets/v1-n480 --name nano480 --imgsz 480
python training/pipeline.py export runs/sentinel/nano640/weights/best.pt --out exports/nano640-fp16 --bits 16
python training/pipeline.py export runs/sentinel/nano640/weights/best.pt --out exports/nano640-int8 --bits 8
```

Treinar no Mac com `--device mps`; usar `--device cpu` se necessário, com custo de
tempo. O treinamento poderá baixar o checkpoint inicial. O app final precisa
empacotar os pesos para operar offline. Nenhum upload de dados é implementado.
O script copia imagens para uma versão isolada do dataset; reservar espaço em disco.

## Critério de escolha

Medir na validação: recall e precisão por classe, erros por condição, mAP, taxa de
abstenção, tamanho do pacote. Escolher limiares na validação. Avaliar o teste
reservado apenas após fixar o candidato. Fazer comparação do checkpoint e de cada
exportação nas MESMAS imagens e configurações. Não selecionar somente por mAP médio.

Como critério inicial de engenharia, investigar qualquer perda superior a 1 ponto
percentual de recall/precisão em relação ao candidato FP16, incluindo por classe e
condição. Isso não é limiar clínico nem aprovação operacional. Incerteza grande ou
classes raras impedem concluir equivalência. Repetir finalistas com múltiplas seeds.

No aparelho: latência p50/p95 captura→tela, FPS por 30 minutos, pico de memória,
bateria e aquecimento. Usar 16 Pro como referência mínima. Exportações e comparações dos pilotos estão nos respectivos relatórios. NMS-free exige decodificador apropriado no app.

Fontes: https://docs.ultralytics.com/modes/train/ e
https://docs.ultralytics.com/integrations/coreml/
