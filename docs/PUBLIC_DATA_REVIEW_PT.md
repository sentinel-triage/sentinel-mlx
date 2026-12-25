# Bases públicas examinadas — SENTINEL

Consulta: 15/09/2026. Público não significa que sirva para todas as tarefas.

| Base e fonte primária | Uso possível | Decisão nesta rodada |
|---|---|---|
| [BloodshotNet](https://huggingface.co/datasets/petre-bit/BloodshotNet-Dataset) | Caixas de sangue aparente e negativos difíceis | Selecionada para piloto de sangue visível; licença declarada CC BY 4.0 |
| [Medical-Human-Pose](https://figshare.com/articles/dataset/Medical-Human-Pose_dataset/24926682) | Posturas em simulações médicas | São imagens de profundidade; não misturar com RGB do iPhone |
| [OpenThermalPose](https://github.com/IS2AI/OpenThermalPose) | Pessoas e pontos corporais em imagens térmicas | Exige modalidade térmica; fora do primeiro modelo RGB |
| [WoundTissue](https://github.com/akabircs/WoundTissue) | Segmentação de tecidos em 147 imagens de feridas | Licença declarada CC BY-NC-SA 4.0; não incorporada ao candidato de uso geral; não representa trauma militar |
| [Wound segmentation / UWM](https://github.com/uwm-bigdata/wound-segmentation) | Segmentação de úlceras de pé | Domínio diferente de trauma agudo; não incorporada ao detector de sangue |
| [HERIDAL / AIR](https://github.com/Accenture/AIR) | Pessoas vistas de cima em busca e salvamento | Candidata futura para detector de pessoas; perspectiva aérea exige avaliação separada |
| [Lying person / angel-reyes](https://universe.roboflow.com/angel-reyes/lying-person-pbvge) | Pessoa deitada | Candidata futura, licença declarada CC BY 4.0; procedência e splits ainda não auditados |

## Proveniência da base selecionada

BloodshotNet foi montada pela equipe Bit a partir de 16 bases Roboflow. Sua ficha
declara CC BY 4.0 para a coleção e fontes. Guardamos a ficha integral para preservar
atribuições. Isso registra a declaração dos publicadores, não constitui auditoria
independente dos direitos sobre cada imagem agregada.

Revisão congelada: `509fc2c32e3d36dd4c2d66c0719dfc28a1b9b819`.
SHA256 do arquivo: `ca31b4c9eba745d6b319326a822a6e3ef876e12ca443351ce2d1a7a46987f279`.
O arquivo contém conteúdo médico e gráfico, inclusive cenas reais e simuladas.
Não distribuímos imagens de vítimas no pacote de resultados.

A base foi concebida principalmente para sangue em conteúdo audiovisual e forense.
Um detector treinado nela não estima sangramento ativo, volume perdido, ferida
específica, hemorragia interna ou urgência clínica. Não substitui o detector de
pessoas do SENTINEL: os modelos cumprem tarefas diferentes.

## Limitações de avaliação

Os arquivos usam nomes numerados; não há IDs de paciente, cena ou sessão
suficientes para demonstrar independência por pessoa/cena. Mantemos a separação
publicada e excluímos duplicatas exatas e hashes visuais iguais, dando precedência
a teste, depois validação. Isso reduz contaminação, mas não elimina quadros
correlacionados. Métricas desta rodada são exploratórias dentro dessa coleção.

Nenhum resultado deve ser descrito como precisão em ambiente militar ou validação
clínica. Antes dessa alegação, é necessário teste externo de cenas de resgate com
anotação qualificada, condições difíceis e separação por cena/pessoa.

## Modelos e dependências

O checkpoint inicial é YOLO26n COCO oficial, obtido da distribuição Ultralytics.
A implementação/linha de modelos Ultralytics usa AGPL-3.0 ou licença Enterprise;
a licença Apache do código original SENTINEL não relicencia essas dependências.
Preservar os termos e atribuições aplicáveis ao distribuir a integração.

## Auditoria efetivamente executada

O ZIP contém 23.511 imagens nos três splits (a ficha anuncia 23.514). Foram
convertidos 24.574 contornos de segmentação em caixas. Embora a ficha diga que
essa conversão já estava feita, os arquivos ainda continham polígonos.
Excluímos 16 imagens com rótulos inválidos e 2.471 imagens com duplicidade exata
ou igualdade de hash visual. Hash igual é uma regra conservadora de filtragem,
não prova de identidade; pode também excluir imagens distintas muito parecidas.

Piloto determinístico com seed 42: 2.048 imagens de treino (1.130 positivas e
918 negativas), 400 de validação (230 positivas) e 400 de teste (240 positivas).
Essa amostra não representa toda a coleção. O teste fica reservado até a seleção
da resolução na validação. O inventário e os hashes acompanham o relatório.
