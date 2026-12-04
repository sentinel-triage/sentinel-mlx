# Base pública para o piloto de postura — 18/09/2026

## Escolha

POLAR, de Wentao Ma e Shuang Liang (2021), contém ações/posturas e caixas por
pessoa. A página original declara CC BY 4.0. Foi usada como proxy de engenharia,
com anotações de ações originais, sem fabricar rótulos clínicos nem gerar rótulos
pela mesma regra geométrica que estamos tentando superar.

- Original e licença declarada: https://data.mendeley.com/datasets/hvnsh7rwz7/1
- DOI: https://doi.org/10.17632/hvnsh7rwz7.1
- Espelho e revisão: https://huggingface.co/datasets/sayantan47/POLAR-Posture-Level-Action-Recognition-Dataset/tree/19442e2dc5771c362f97074002bc3b7d4a694b55
- SHA256 do ZIP e auditoria: `research/posture-pilot/audit.json`.

## Achados da auditoria

O arquivo contém 35.324 imagens. A ordem de classes na página do espelho difere
da ordem no YAML e nos JSONs. O pipeline usa nomes de ações dos JSONs; o YAML e
os rótulos YOLO auditados concordaram. Foram removidas 304 imagens em grupos de
duplicatas: ID de origem, hashes exatos e hash perceptual com distância até 4.
Cinco anotações pequenas, inválidas ou ambíguas foram excluídas pelo filtro.

Os splits originais foram preservados. Cada grupo duplicado conserva uma imagem,
com precedência teste > validação > treino. Foram selecionados 1.200 exemplos por
classe em treino, 250 em validação e 300 em teste: 7.000 recortes ao todo. Não há
sobreposição por imagem, grupo ou hashes exatos entre os splits selecionados.
Não temos IDs confiáveis de pessoa/sessão; isso não prova independência de sujeitos
nem remove todas as imagens de cenas semelhantes.

## Rótulos e revisão visual

Mapeamento: `lying→lying`, `sit→sitting`, `stand→standing`; seis ações restantes
viram `other`. Caminhar não recebe rótulo de ferimento leve. `Other` é uma classe
heterogênea de ações conhecidas, não detector de qualquer situação desconhecida.

Inspeção exploratória de 32 recortes de treino (oito por classe) encontrou imagens
parciais, uma ilustração, marcas de banco de imagens e exemplos de `lying` que
parecem pessoas em pé ou apenas apoiadas. Não foi uma revisão sistemática nem
uma medição de taxa de erro. Os rótulos foram preservados para documentar o proxy;
não devem ser tratados como verdade clínica ou como postura humana revisada.

Os nomes de origem incluem Getty. A declaração CC BY do repositório não é uma
auditoria independente dos direitos das fotos subjacentes. Não redistribuímos
imagens; a adequação dos direitos para uso comercial continua sem confirmação.
O piloto é pesquisa exploratória, sem promoção automática ao app de campo.

## Alternativas examinadas

- MPII: anotações para pesquisa, imagens sem autorização comercial segundo os
  autores; não resolve diretamente postura anotada nem a questão de direitos.
  https://www.mpi-inf.mpg.de/departments/computer-vision-and-machine-learning/software-and-datasets/mpii-human-pose-dataset/download
- NICR Multi-Task: profundidade, sem classe deitado e acesso acadêmico por pedido;
  não atende ao primeiro baseline RGB com download aberto.
  https://github.com/TUI-NICR/nicr-multi-task-dataset
- Bases de acelerômetros não são substitutas de imagens para este classificador.

## Próximo conjunto necessário

Recortes com rótulos revisados por pessoas, autorização de uso verificável,
identificadores de participante/cena e condições de resgate. Até lá, os números
medem concordância com o proxy POLAR. Casos de fumaça, baixa luz, oclusão, equipamento
e lesões de explosão não foram validados por este experimento.
