# Fase 0 — IDs e duração de postura observada

O modo opcional ByteTrack associa detecções de pessoas entre quadros e mostra
um ID e o tempo de observação contínua na postura estimada. A postura ainda é
uma heurística geométrica; não houve treinamento de um classificador de postura.
Tempo observado não informa tempo desde o trauma nem prioridade clínica.

## Executar no Mac

Depois da instalação normal e do download dos pesos descritos no README:

```bash
pip install -r requirements-tracking.txt
python webcam_demo.py --track
```

Sem `--track`, a demonstração mantém o modo sem rastreador. O pacote opcional
fixa Ultralytics 8.4.153 e lap 0.5.12. Ultralytics tem licença AGPL-3.0 ou
comercial; a licença Apache do repositório não substitui a das dependências.
Esse backend desktop traz dependências como PyTorch: não é a implementação
nativa proposta para o iPhone.

## Regras de observação

- Detecções novas exigem confiança de 0,4. Detecções acima de 0,1 podem manter
  um ID já associado, conforme ByteTrack.
- Só aparecem pessoas associadas a uma detecção do quadro atual. Caixas apenas
  previstas pelo rastreador não aparecem na tela.
- O contador reinicia ao mudar de postura, faltar uma observação ou ocorrer
  intervalo superior a um segundo. Uma falha da câmera encerra a captura.
- O buffer de associação é de 30 quadros, não 30 segundos. Um ID pode retornar,
  mas isso não recupera o tempo de observação perdido.
- Cruzamentos, oclusões e movimento de câmera podem trocar IDs. Não há garantia
  de reidentificação nem avaliação de rastreamento em cenário real nesta entrega.

## Verificação

Oito testes passaram: quatro do relógio de observação, três usando ByteTrack
real com detecções sintéticas e um do loop real de desenho com câmera e detector
simulados. Verificam continuidade, baixa confiança, perda e retorno, postura,
intervalos, timestamps, entradas inválidas e encerramento da captura.

```bash
PYTHONPATH=. YOLO_AUTOINSTALL=false python -m unittest discover -s tests -v
PYTHONPATH=. python benchmarks/benchmark_tracking.py --out tracking-overhead-local.json
```

### Custo do rastreador isolado

500 atualizações após 30 de aquecimento por cenário, macOS arm64,
Python 3.12.14. Resultados completos em `research/tracking-overhead.json`.

| Pessoas sintéticas | Mediana | Percentil 99 |
|---|---:|---:|
| 1 | 0,138 ms | 0,220 ms |
| 10 | 0,432 ms | 0,571 ms |
| 50 | 1,644 ms | 1,972 ms |

Inclui associação e relógio de postura. Exclui inicialização, detector, captura
e interface. Não representa FPS do sistema nem velocidade no iPhone. A câmera
física com MLX e a convivência das dependências no ambiente final ainda precisam
ser verificadas. O teste sintético não mede precisão em multidões ou desastres.
