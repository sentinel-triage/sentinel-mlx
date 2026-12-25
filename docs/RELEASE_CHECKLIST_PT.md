# Checklist de lançamento: GitHub, datasets e paper

Estado em 4 de dezembro de 2026 (branch `launch/main-integration`). **Nada foi publicado.**
- **Repositório:** continua privado.
- **Hugging Face:** nenhum dataset foi enviado.
- **Paper:** não foi submetido.

Este documento deixa tudo pronto e diz o que depende de você.

## 1. Auditoria do histórico (feita em 1º/12/2026)

Quando o repositório abrir, todo o histórico de commits e as pré-releases também abrem. Resultado da varredura em todas as branches:

| Verificação | Resultado |
|---|---|
| E-mail dos commits | Só `…@users.noreply.github.com` e o e-mail noreply de um assistente de código. O e-mail pessoal não aparece. |
| E-mails no conteúdo | Só o contato público `studentcnnbd@gmail.com` |
| Chaves e tokens (OpenAI, GitHub, Hugging Face, AWS, Slack, Google, chaves privadas) | Nenhum |
| Caminhos locais (`/Users/…`) | Nenhum nos arquivos versionados |
| Arquivos grandes, imagens, vídeos, pesos | Nenhum no histórico; o maior arquivo tem menos de 2 MB |
| Dados de terceiros | Rótulos e caixas do POLAR em `research/posture-pilot/data-manifest.json.gz` (CC BY 4.0, permitido com atribuição, agora registrada em `THIRD_PARTY_NOTICES.md`). Os demais arquivos de evidência só têm números agregados ou identificadores. |

## 2. Decisões suas antes de abrir

- [ ] **Licença do código.** O código continua AGPL-3.0, porque depende do yolo-mlx e do Ultralytics. Para licenciar o código só sob contrato, há dois caminhos: trocar o detector por um Apache-2.0 (RF-DETR de Nano a Large, ou D-FINE) e refazer as medições, ou comprar a licença comercial do Ultralytics.
- [ ] **Bloqueia a publicação: release do piloto de feridas** (`wound-pilot-2026-09-30`). Os pesos foram treinados com fotos de pacientes do desafio FUSeg (UWM BigData Lab), e nenhuma licença de redistribuição nem base de consentimento foi documentada (`docs/WOUND_PILOT_EN.md`). Isso cai na regra de não publicar dados sem base de consentimento documentada. A release é a **única cópia** desses pesos: no disco e no SSD só existem o código, o relatório e os hashes. Opções:
  1. Guardar uma cópia privada do anexo (256 KB) e apagar a release antes de abrir. O código e o relatório podem continuar, porque não contêm imagens.
  2. Pedir aos organizadores do FUSeg os termos e a base de consentimento, e manter a release só se a resposta permitir.
- [ ] **Bloqueia a publicação: dados de terceiros com pessoas (gate 5).** Não há imagens no repositório, no histórico, nos anexos das releases, no pacote do SENTINEL-Bench nem no depósito do Dataverse. O risco está em três lugares (conferido em 2/12/2026):
  - **Nomes da Getty:** os 7.000 nomes originais em `research/posture-pilot/data-manifest.json.gz` contêm "getty". São fotos da Getty, com direitos não verificados. O arquivo está no histórico, então apagá-lo agora não basta.
  - **Pesos treinados com fotos de pessoas:** `posture-pilot-2026-09-18` (POLAR), `blood-pilot-2026-09-16` (BloodshotNet) e `wound-pilot-2026-09-30` (FUSeg, item acima).
  - **Dados derivados:** o SENTINEL-Bench e o depósito do Dataverse têm só os identificadores renomeados das fontes (por exemplo `images/test/p1_00004.jpg`), mais caixas e previsões nossas. Não têm nenhum nome da Getty. **Decidido em 4/12/2026: saem com aviso de direitos.** O aviso está no cartão do Bench (seção *Rights in the source images* e uma confirmação a mais no formulário de acesso) e no item 6 dos termos do depósito.

  O C2A só foi usado para avaliar modelos congelados; nenhum peso foi treinado com ele.
- [ ] **Alexis Armstrong na coautoria (decidido em 7/12/2026).** Alexis assina o software e o paper junto com você, como *Chief Security Officer* do SENTINEL. Contribuições: concepção e estrutura do projeto, produto e demo, e a defesa de abrir o projeto como open source. Alexis não atua em pesquisa de IA, então a afiliação no paper é "Independent", sem "researcher". Falta de Alexis:
  - o aceite escrito da versão final do paper, que é condição de autoria;
  - a afiliação (cidade e país), o ORCID e a bio;
  - o OK na narrativa *From_Award_to_Open_Project* e na linha do README.
  Recomendado: que Alexis faça pela própria conta do GitHub (`domainhaus`) contribuições que fiquem no histórico, como um `SECURITY.md` com a política de reporte de vulnerabilidades, que o repositório ainda não tem, e a revisão do PR de lançamento.
  O título vai sempre por extenso e sem sigla. CSO é um cargo comum de empresa, mas CSSO e PSO são cargos formais de programas de defesa dos EUA (*Contractor Special Security Officer*, *Program Security Officer*). A bio pública segue a regra de não citar defesa; mencionar o passado militar é uma decisão de vocês dois.
- [ ] **Pesos nas pré-releases.** As três pré-releases (`posture-pilot-2026-09-18`, `blood-pilot-2026-09-16`, `wound-pilot-2026-09-30`) ficam públicas junto com o repositório. Para mantê-las privadas sem apagar nada, converta cada uma em rascunho antes de abrir (`gh release edit TAG --draft`): rascunhos só aparecem para quem tem permissão de escrita. Depois, confira sem login que o link do anexo não abre. A CI do iOS baixa dois desses anexos e pode precisar de permissão de escrita no token.
- [ ] **Commits com IA no histórico** (commits de assistentes de código de IA e trailers `Co-Authored-By` desses assistentes). Recomendação: manter. Reescrever muda os hashes e as datas que servem de prova de autoria, exige force-push e esconderia um uso que o paper já declara na seção *Use of generative AI*, que a revista pede.
- [ ] **Revisão jurídica** da licença de dados (`sentinel-data/LICENSE-DATA.md`), inclusive a cláusula de foro, e do termo de consentimento (`sentinel-data/sentinel-mci/CONSENT_PT.md`).
- [x] **ORCID.** `0009-0005-6288-1135`, já no `CITATION.cff`. Use o mesmo na submissão ao JRTIP e no Zenodo.

## 3. Abrir o GitHub

1. **Levar a branch `launch/main-integration` ao `main`, com merge comum e sem force-push.** Ela parte do `main` atual (AGPL, bio corrigida, URLs da sentinel-triage, `CITATION.cff` com Alexis) e junta toda a pesquisa dos PRs #1 a #9. Depois do merge, esses PRs podem ser fechados.
2. **Trocar o parágrafo da licença no README.** Onde hoje diz *"The repository is private and the code is shared on reasonable request (studentcnnbd@gmail.com)."*, escreva: *"The source code is public under this license."*
3. **Atualizar o manuscrito**, se o repositório abrir antes da submissão: na seção *Code availability*, trocar "held in a private repository and available on request" pelo link público.
4. **Tornar público** o `sentinel-triage/sentinel-mlx`, conforme o plano de lançamento, só depois do aceite de Alexis e do seu "publica".
5. **Zenodo:** ligue a conta do GitHub ao Zenodo, ative o repositório e publique uma release (`v1.0.0`). O Zenodo lê o `CITATION.cff` e gera um DOI com o seu nome.

## 4. Publicar o SENTINEL-Bench no Hugging Face

**Liberado com aviso de direitos (decisão de 4/12/2026).** Ainda espera o aceite de Alexis e o seu "publica".

O pacote pronto está em `runs/datasets/sentinel-bench`: 31 arquivos, 13,2 MB, com checksums.
1. **Reconstruir, se mudou alguma coisa:** apague a pasta e rode `python training/datasets/build_bench.py --out runs/datasets/sentinel-bench --report research/sentinel-bench/reproduction.json`. O build precisa terminar com `72 checks, 0 failed`.
2. **Entrar na sua conta:** `hf auth login`, com o seu token, digitado por você.
3. **Enviar para um repositório privado:** `python training/datasets/push_to_hub.py upload --folder runs/datasets/sentinel-bench --repo USUARIO/sentinel-bench --confirm`.
4. **Conferir a página:** o cartão, o formulário de pedido de acesso e os arquivos.
5. **Abrir com acesso aprovado por você:** `python training/datasets/push_to_hub.py publish --repo USUARIO/sentinel-bench --confirm`.
6. **Depois que o paper tiver DOI**, acrescente-o à seção *Citation* do cartão.

O SENTINEL-MCI só sobe depois da coleta. O script recusa um cartão marcado como planejado.

## 5. Paper (JRTIP)

- [ ] **Depósito no Dataverse:** o pacote está em `runs/deposit/sentinel-polar-rerun.zip`. Liberado com aviso de direitos no item 6 dos termos (decisão de 4/12/2026). Depois de depositar, troque `[DOI to be added at deposit]` no manuscrito e recompile.
- [ ] **Seção 5.4:** versões e datas das ferramentas.
- [ ] **Sua revisão final** e a compilação no Overleaf.
- [ ] **Campo de uso de IA** no sistema da revista.
- [ ] **Suplemento:** enviar `sentinel_jrtip_v6_supplementary.pdf`.
- [ ] **Preprint no arXiv:** confira antes a política de preprint da revista.

## 6. SENTINEL-MCI

Siga `sentinel-data/sentinel-mci/PROTOCOL_PT.md`, Seção 14:
- [ ] aprovação do CEP;
- [ ] parceiros e três locais;
- [ ] avaliador START certificado;
- [ ] termos de consentimento assinados.

## 7. Registrar evidências de impacto

Guarde desde o primeiro dia:
- os pedidos de acesso aprovados (quem, instituição, finalidade);
- os downloads;
- as citações (perfil no Google Scholar);
- as licenças assinadas;
- os convites para revisar artigos;
- a cobertura na mídia;
- as cartas de especialistas que usaram o trabalho.

É isso que mostra o uso por terceiros. O formulário de acesso do Hugging Face já registra quem pediu e para quê.
