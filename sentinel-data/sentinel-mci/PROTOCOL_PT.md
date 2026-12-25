# SENTINEL-MCI: protocolo de coleta e anotação

Versão 0.1, 1º de dezembro de 2026. **Nada foi coletado ainda.** Este protocolo substitui o
rascunho de campo de setembro (`research/field-protocol/`) e precisa ser revisado pelo comitê de
ética (CEP) e pelos parceiros antes de qualquer filmagem. Ele não decide se a pesquisa é dispensada
de avaliação ética: quem decide é o CEP.

## 1. Para que serve

Os estudos de novembro mostraram que o gargalo é **detectar** pessoas no chão, e que nenhum dado
público mostra vítimas em cena de desastre filmadas do chão. Este dataset existe para medir e
treinar exatamente isso, e para testar o que o blueprint propõe:

| Pergunta | O que o dataset fornece |
|---|---|
| O detector acha pessoas no chão com câmera de mão, baixa e em cena de desastre? | Caixas de todas as pessoas, com altura da câmera e condições |
| Quantas caixas falsas aparecem em escombros, névoa e pouca luz? | Quadros anotados por completo, inclusive sem ninguém |
| A postura em 7 classes é classificável (H1)? | Postura por pessoa em 7 classes |
| O tempo e as transições de postura acrescentam algo (H2)? | Trilhas por pessoa ao longo do vídeo |
| A postura concorda com a triagem START (H5)? | Categoria START dada por um profissional certificado, por vítima |

O estudo com socorristas (H4) é outro protocolo, com outro CEP, e fica fora deste documento.

## 2. Simulação, não clínica

São simulados com voluntários adultos, maquiagem de trauma e objetos cenográficos.
- Não há feridos reais, fogo real, explosivos nem fumaça tóxica.
- A névoa teatral só é usada com aprovação de segurança do local.
- Sangue e ferimentos simulados são sempre marcados como simulados.

**A postura não pode codificar a gravidade no roteiro.** Os cartões de vítima incluem:
- pessoas de pé com condição urgente;
- pessoas deitadas sem lesão.

Assim o dataset não ensina que "deitado = grave".

## 3. Ética e base legal

- **CEP:** submissão pela Plataforma Brasil, conforme as Resoluções CNS 466/2012 e 510/2016, por meio de uma instituição parceira que tenha CEP.
- **LGPD (Lei 13.709/2018):** imagens de pessoas identificáveis são dados pessoais. O consentimento é específico, destacado e por finalidade (ver `CONSENT_PT.md`), e pode ser revogado.
- **Pseudônimos:** cada participante recebe um pseudônimo (`P001`…). A tabela que liga nomes a pseudônimos fica fora do dataset, cifrada e com acesso só do pesquisador responsável.
- **Rostos borrados por padrão** na liberação. Rosto sem borrar só sai com o consentimento específico para isso.
- **Passantes não cadastrados:** o quadro onde aparecem nunca é liberado.
- **Revogação:** quem revoga sai da versão seguinte. Os licenciados são avisados para apagar o que receberam (cláusula 3.4 da licença).
- **Drone:** só com autorização do local e conforme as regras da ANAC e do DECEA.

## 4. Parceiros e local

O caminho mais barato e realista é **acompanhar simulados de múltiplas vítimas que já acontecem**, como os de Corpo de Bombeiros, SAMU, Defesa Civil, hospitais e cursos da área da saúde, com autorização escrita da instituição. Um parceiro clínico também fornece o avaliador START certificado. O ideal é que seja coautor.

Treino, validação e teste precisam de **locais e participantes diferentes** (Seção 10). Planeje três locais desde o início.

## 5. Participantes

| Papel | Quem | Observação |
|---|---|---|
| Vítima simulada | Voluntário adulto com cartão de vítima | O cartão define a condição simulada, se a pessoa anda ou não, e a postura inicial |
| Socorrista | Profissional ou estudante em treinamento | Aparece na cena e pode filmar com a câmera de mão |
| Avaliador START | Profissional certificado (`R01`…) | Classifica cada vítima no local, sem ver o modelo nem os anotadores |
| Espectador | Voluntário cadastrado | Pessoa de pé sem papel clínico, útil como negativo |

Inclusão: 18 anos ou mais e consentimento assinado. Exclusão: condição que torne desconfortável deitar no chão ou usar maquiagem.

Busque variedade de corpo, roupa, tom de pele e idade adulta. Registre só o necessário: o dataset não guarda idade, gênero nem raça.

## 6. Cenários

Cada sessão (`S001`…) é um cenário de cerca de 10 minutos num local (`L01`…). Ela é registrada em `sessions/S001.json` (ver `schema.json`). Varie uma coisa de cada vez quando possível.

| Fator | Níveis |
|---|---|
| Ambiente | interno, externo, misto |
| Luz | dia, crepúsculo, noite com luz artificial, pouca luz |
| Névoa | nenhuma, névoa teatral |
| Escombros cenográficos | sim, não |
| Vítimas na cena | cerca de 5, 10, 20 |

## 7. Câmeras

| Câmera | Montagem | Altura | Por quê |
|---|---|---|---|
| Celular do socorrista | na mão, andando | 1,3–1,6 m | É o uso pretendido |
| Câmera de peito | colete | cerca de 1,2 m | Mãos livres |
| Tripé baixo | fixo | cerca de 0,8 m | Comparável ao E-FPDS |
| Tripé alto | fixo | cerca de 2,5 m | Visão geral, trilhas longas |
| Drone (opcional) | voo | até 15 m | Comparável ao AIDER e ao C2A |

- **Gravação:** 1920×1080 ou mais, a 30 fps.
- **Sincronia:** no início de cada sessão, mostre para todas as câmeras um QR com a hora, ou bata uma claquete.
- **Registro:** aparelho, montagem e altura medida, em `session.json`.

## 8. Do vídeo à anotação

1. **Extração:** 2 quadros por segundo por câmera para anotação (`frames/S001/C01/000123.jpg`). O vídeo completo fica guardado para estudos temporais.
2. **Hash:** o SHA-256 de cada quadro vai no registro dele.
3. **Borramento:** os rostos são borrados antes da liberação (`faces_blurred`).
4. **Caixa:** cada pessoa visível recebe uma caixa justa à parte visível do corpo (`box_xyxy`, em pixels).
5. **Campos por pessoa:**
   - `track_id`: fixo para a mesma pessoa na mesma câmera;
   - `participant_id`;
   - `role`;
   - postura;
   - `posture_uncertain`;
   - oclusão;
   - `truncated`.
6. **Quadros sem ninguém** também são anotados (lista vazia), para medir caixas falsas.

### Classes de postura

| Classe | Definição | Equivalente POLAR | No chão |
|---|---|---|---|
| `standing` | Em pé, peso sobre os pés, tronco ereto | standing | não |
| `sitting` | Sentado, tronco sustentado (chão, cadeira, escombro) | sitting | não |
| `slumped` | Sentado ou apoiado com o tronco caído, sem se sustentar | sitting | não |
| `kneeling_crouching` | Ajoelhado ou agachado | other | não |
| `lying_supine` | Deitado de costas | lying | sim |
| `lying_prone` | Deitado de bruços | lying | sim |
| `lying_side` | Deitado de lado, inclusive em posição de recuperação | lying | sim |

**Casos difíceis:**
- Em transição: rotule a postura do instante.
- Meio sentado, meio deitado: rotule o que o tronco faz.
- Postura que não dá para ver: rotule o melhor palpite com `posture_uncertain`.

### Qualidade

1. Dois anotadores treinados rotulam, de forma independente, um subconjunto de calibração de pelo menos 10% dos quadros, estratificado por sessão e câmera (`double/A01/`, `double/A02/`).
2. A concordância sai de `python sentinel_mci.py agreement`: kappa de postura em 7 classes e em "no chão contra não", e IoU médio das caixas. Reporte esses valores.
3. As divergências são resolvidas por um terceiro. O rótulo final vai em `labels/`, e os rótulos originais ficam guardados.

### Referência START

O avaliador certificado classifica cada vítima no local, em cada sessão:
- **Categorias:** `minor`, `delayed`, `immediate` ou `expectant`.
- **Registro:** em `reference/start.jsonl`, junto com o cartão de vítima e se o roteiro dizia que a pessoa anda.
- **Independência:** essa referência nunca é derivada da postura.

## 9. Validação

`python sentinel_mci.py validate ROOT --hash` confere:
- o esquema;
- tamanhos de quadro e caixas;
- consentimento de toda pessoa rotulada;
- trilhas consistentes;
- hashes;
- referências START sem vítima, e vítimas sem referência.

Nada é liberado com erro.

## 10. Divisão em treino, validação e teste

`python sentinel_mci.py split ROOT` junta sessões que compartilham local ou participante e põe cada grupo inteiro numa partição só. Assim **nenhum lugar e nenhuma pessoa aparecem em duas partições**. Se tudo estiver ligado (os mesmos voluntários em todo lugar), a ferramenta recusa.

- **Na prática:** filme treino, validação e teste em três locais, cada um com seu grupo de voluntários.
- **Teste congelado:** o teste é fechado antes de qualquer comparação de modelos. Limiares e arquiteturas são escolhidos só na validação.

## 11. Tamanho do piloto

| Item | Alvo |
|---|---|
| Locais | 3 (treino, validação, teste) |
| Sessões | 7 (4 de treino, 1 de validação, 2 de teste) |
| Participantes | cerca de 25 por local, sem repetir pessoas entre locais (15 vítimas, 5 socorristas, 5 espectadores) |
| Câmeras por sessão | 4 |
| Quadros anotados | cerca de 7 × 4 × 10 min × 60 s × 2 fps ≈ 34.000 |

É uma estimativa para orçar a anotação, não uma meta estatística. Depois do piloto, dimensione pelo intervalo de confiança que quiser para o recall de pessoas no chão, contando por sessão e não por quadro, porque quadros vizinhos são correlacionados.

## 12. Liberação

`python sentinel_mci.py package ROOT --splits splits.json --out RELEASE` monta a versão para o Hugging Face. Ela tem:
- quadros por partição, com `metadata.jsonl`;
- `reference.jsonl`;
- esquema, licença, manifesto e checksums.

O pacote **remove** todo quadro que tenha:
- um passante não cadastrado;
- alguém que revogou o consentimento;
- alguém sem consentimento de liberação;
- um rosto sem borrar de quem não autorizou isso.

A publicação é com acesso controlado, sob a SENTINEL Research Data License. O uso comercial só acontece se o termo de consentimento tiver a opção comercial marcada por todos que aparecem.

## 13. O que reportar

- **Detecção:** recall de pessoas no chão e das demais, e caixas falsas por quadro sem ninguém. Tudo por altura de câmera, luz, névoa e escombros.
- **Postura:** F1 por classe, macro-F1 e calibração.
- **Concordância:** entre anotadores, e entre postura e START.
- **Incerteza:** intervalos por bootstrap de sessões, não de quadros.

## 14. Antes de filmar

- [ ] Parecer aprovado do CEP
- [ ] Autorização escrita do local e da instituição do simulado
- [ ] Termos de consentimento assinados (duas vias) e registro em `consent/registry.jsonl`
- [ ] Avaliador START certificado confirmado
- [ ] Plano de segurança do local (piso, névoa, calor, hidratação)
- [ ] Câmeras configuradas, alturas medidas, relógios sincronizados
- [ ] Tabela de pseudônimos guardada fora do dataset
