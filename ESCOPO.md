# Modelo de Grafos — Estudo e Aplicação de Grafos

**Projeto** · Análise de rede de relacionamento no Nashville Meetup  
**Status** · Planejamento  
**Referências** · [Dataset Nashville Meetup Network](https://www.kaggle.com/datasets/stkbailey/nashville-meetup) · [Tutoriais originais com NetworkX](https://github.com/stkbailey/nashnetx)

O projeto começa pela exploração dos CSVs e segue em duas macroseções. A primeira ensina grafos a partir das relações identificadas nos dados. A segunda desenvolve **um recomendador Top 5 de grupos novos por membro**. A hipótese é que a estrutura da rede melhora a recuperação e a ordem dos primeiros vínculos observados em relação a um baseline tabular.

## O que é o Nashville Meetup

Meetup é uma plataforma em que pessoas formam grupos em torno de interesses comuns e organizam eventos. Um grupo pode promover vários encontros ao longo do tempo. Para cada evento, um membro pode registrar um RSVP, isto é, uma resposta ao convite. O **Nashville Meetup Network** é um recorte histórico de grupos da região de Nashville, no Tennessee, organizado para um tutorial de análise de redes com NetworkX. Na cópia local, os eventos associados a RSVPs vão de novembro de 2015 a outubro de 2017. [Dataset](https://www.kaggle.com/datasets/stkbailey/nashville-meetup) · [Projeto original](https://github.com/stkbailey/nashnetx)

### Qual decisão de negócio o modelo apoiaria

Imagine uma área do aplicativo chamada **Grupos para descobrir**, com cinco espaços por membro. A decisão é quais grupos exibir e em que ordem. Para o membro, uma lista relevante reduz o esforço de procurar comunidades com interesses próximos. Para os organizadores, pode ampliar a descoberta de grupos de nicho. Para a plataforma, o sinal de engajamento escolhido é o primeiro RSVP observado em um evento do grupo.

Por exemplo, um membro já interagiu com um grupo de Python. Alguns membros desse grupo também aparecem no histórico de um grupo de visualização de dados. Esse caminho **membro → grupo de Python → outros membros → grupo de visualização** oferece um sinal de afinidade que pode acrescentar informação à categoria e à popularidade. A hipótese será testada comparando quanto cada abordagem recupera de vínculos futuros nas cinco primeiras posições, inclusive para grupos menos populares.

O estudo é uma simulação offline de recomendação. Os arquivos disponíveis registram relações e eventos. Para medir se a exposição à recomendação **causa** novos RSVPs, seria necessário observar quem recebeu as sugestões e conduzir uma avaliação controlada. Presença física, adesão formal a um grupo e impacto em retenção são desfechos distintos do RSVP usado neste estudo.

## Como os notebooks serão desenvolvidos

Optou-se pela organização dos três notebooks de referência. Cada notebook começa com título, contexto e pergunta da etapa, seguidos de imports e configurações. Títulos principais numerados em laranja e subtítulos numerados em verde reproduzem a hierarquia visual dos exemplos. As duas macroseções organizam a trilha de notebooks descrita ao final.

| Momento | Formato |
| --- | --- |
| Antes de um bloco relevante | Markdown breve com objetivo, intuição, hipótese, decisão técnica e resultado esperado. Introduzir uma equação quando ela esclarecer o cálculo e definir seus símbolos. |
| Durante a implementação | Células de código curtas, em ordem de execução, com saídas que permitam inspecionar a transformação. Demonstrar as operações centrais em um exemplo pequeno antes de usar bibliotecas ou abstrair a lógica em funções. |
| Após um resultado relevante | Markdown com a interpretação, a limitação que afeta a leitura e a decisão para a etapa seguinte. Gráficos indicam população, período, unidades e legenda quando aplicáveis. |

Por exemplo, antes de calcular grau ponderado, apresentar $s_i=\sum_j w_{ij}$ e mostrar que um membro com três interações em um grupo e duas em outro tem grau 2 e grau ponderado 5. Depois da execução, interpretar se os membros de maior grau ponderado se destacam pela frequência ou pela diversidade de grupos. Manter o Markdown leve e preciso, com hipóteses e unidades explícitas.

## 0. Exploração inicial das bases

Os sete arquivos abaixo estão em `data/`. Os cabeçalhos confirmam que RSVP e evento compartilham `event_id` e `group_id`, e que a tabela de eventos fornece `time`. O RSVP fornece o vínculo, e a data do evento será a referência temporal inicial. A unidade do timestamp, a cobertura e a consistência das chaves ainda serão verificadas na ingestão.

| Arquivo | Entidades ou relacionamento | Uso planejado |
| --- | --- | --- |
| `rsvps.csv` | Membro–evento | Reconstruir o histórico. São 126.813 registros, 24.631 membros, 19.031 eventos e 602 grupos representados |
| `meta-events.csv` | Evento, com grupo, nome e horário | Ordenar o histórico pela data do evento. São 19.307 registros |
| `meta-groups.csv` | Grupo, com nome, categoria, contagem cadastral e organizador | Descrever 602 grupos. Usar atributos no modelo após conferir sua disponibilidade histórica |
| `meta-members.csv` | Membro, com nome e localização | Auditar a cobertura dos 24.591 registros de metadados sem publicar dados pessoais |
| `member-to-group-edges.csv` | Membro–grupo | Descrever a rede agregada e reconciliar suas 45.583 linhas com os 45.292 pares distintos obtidos dos RSVPs |
| `group-edges.csv` | Grupo–grupo | Explorar 6.692 arestas agregadas. O peso representa membros em comum |
| `member-edges.csv` | Membro–membro | Explorar 1.176.368 arestas agregadas. O peso representa grupos em comum |

Na checagem exploratória, os RSVPs não apresentaram duplicidades na chave composta `event_id`, `member_id` e `group_id`. Todos encontraram um evento na junção pelas chaves `event_id` e `group_id`. Ainda será preciso reconciliar os arquivos de arestas, medir cobertura de metadados e confirmar o fuso do horário. Como os RSVPs fornecem apenas as chaves do vínculo, o relógio da análise é a **data do evento**, com a hipótese de que o registro para um evento passado já estaria disponível no corte. A cobertura da coleta limita a leitura do primeiro vínculo ao primeiro **observado** no histórico disponível.

1. **Dicionário e granularidade.** Ler cada CSV separadamente e documentar o que uma linha representa, tipos, unidades, domínios e chaves candidatas. Diferenciar atributos cadastrais, interações e agregados.
2. **Perfil das variáveis.** Resumir ausências, cardinalidade, categorias, distribuições de pesos e eventos por período. Medir cobertura dos atributos úteis e identificar campos pessoais que serão excluídos da modelagem.
3. **Junções e reconciliação.** Verificar cardinalidades e chaves órfãs. Comparar os pares e pesos reconstruídos dos RSVPs com as listas de arestas agregadas, registrando divergências.
4. **Disponibilidade temporal.** Avaliar período observado, cobertura por membro e grupo e quais atributos podem ser reproduzidos em cada corte. Consolidar a fonte escolhida e as limitações para cada etapa do projeto.

## Parte I · Introdução a grafos

### I.1 Fundamentos e construção da rede

- Definir nós, arestas, pesos, grau, grau ponderado, vizinhança, caminhos e componentes conexos.
- Comparar grafos direcionados e não direcionados. No bipartido, a aresta não direcionada registra uma interação entre dois tipos de entidade.
- Montar à mão uma lista de adjacência e uma matriz membro–grupo. Em seguida, reproduzir o exemplo com NetworkX e discutir o custo de uma matriz densa.
- Construir o bipartido a partir das tabelas, distinguir os tipos de nó mesmo quando os identificadores coincidirem e comparar as suas projeções. Em um exemplo com dois membros e um grupo compartilhado, mostrar como duas arestas bipartidas geram uma aresta membro–membro de peso um.
- Visualizar um subgrafo com legenda por tipo de nó e espessura por peso. Explicitar o recorte e usar semente 42 no layout.

### I.2 Análise da rede

- Medir cobertura, distribuição de graus e pesos, componentes e concentração da atividade.
- Comparar centralidades de grau e intermediação. Ao usar caminhos ponderados, justificar como a frequência de interação será convertida em distância.
- Explorar comunidades nas projeções com Louvain e interpretar tamanho, composição e modularidade. Avaliar a sensibilidade a grupos muito grandes, pois uma única afiliação pode criar muitas arestas na projeção.
- Interpretar hubs e pontes por atividade e categoria. Relações observadas dependem da cobertura da coleta, da atividade dos usuários e da disponibilidade de eventos.
- Voltar às tabelas para interpretar os resultados. Por exemplo, cruzar grau de grupo com volume de eventos e categoria para investigar se a centralidade reflete oportunidade de interação ou um padrão relacional próprio.

## Parte II · Desenvolvimento do projeto supervisionado

### II.1 Problema, target e base de modelagem

A tarefa é ranquear, para cada membro em um corte temporal, grupos elegíveis com os quais ele poderá ter seu primeiro RSVP observado. Adota-se **30 dias como horizonte inicial**. Para manter o mesmo critério da checagem exploratória, o corte $t$ é o início da janela futura. O histórico usa eventos com data estritamente anterior a $t$. O target $y_{m,g,t}$ vale 1 quando a primeira data de evento associada ao par $(m,g)$ se encontra em $[t,t+30\text{ dias})$ e 0 quando esse vínculo está ausente em uma janela completa de observação. Um zero pode corresponder a um grupo que o membro sequer conheceu.

O conjunto de positivos de um membro pode ter zero, um ou vários grupos. O modelo atribui um score $s_{m,g,t}=f(X_{m,g,t})$ a cada par elegível. A entrega é a lista ordenada dos cinco maiores scores, ou de todos os grupos elegíveis quando houver menos de cinco.

1. **Construir o histórico.** Unir RSVPs e eventos, validar a data e calcular a primeira data observada de cada par.
2. **Gerar a base de candidatos.** Criar uma linha por membro, grupo e corte. Começar pontuando todos os grupos conhecidos no histórico, excluindo pares já vinculados. Medir separadamente o volume de entidades novas. Depois, comparar filtros por afinidade, similaridade colaborativa ou vizinhança, medindo o recall dos candidatos antes do ranking.
3. **Anexar o target.** Marcar as primeiras interações na janela futura e usar somente cortes com 30 dias completos. Registrar populações, prevalência e eventuais amostragens de negativos no treino.
4. **Construir e incorporar features.** Gerar os atributos tabulares e os snapshots do grafo em cada corte. Incorporar métricas por membro, grupo e par com checagem das chaves e da data máxima de entrada.
5. **Congelar os conjuntos de avaliação.** Manter os mesmos pares e rótulos entre modelos. Medir quantos vínculos futuros a geração de candidatos consegue recuperar antes do ranqueamento.

Como evidência preliminar, um corte em **1º de agosto de 2017** produziu **1.100 primeiros vínculos observados entre entidades já conhecidas**, distribuídos entre **841 membros**, no horizonte de 30 dias. O volume sustenta o piloto. A viabilidade dos cortes definitivos depende da prevalência e da cobertura por partição.

### II.2 Graph Feature Engineering

O baseline tabular usará contagens de RSVP, recência, popularidade histórica e afinidade por categoria, calculadas diretamente nas tabelas anteriores ao corte. As versões com grafo compartilharão esse baseline para medir o incremento dos sinais estruturais. Por exemplo, frequência de RSVP mede atividade e grau conta grupos distintos. Algumas variáveis estruturais e tabulares podem coincidir. Nesse caso, a ablação manterá a informação comum no baseline e medirá o ganho dos sinais adicionais.

| Nível | Variáveis candidatas |
| --- | --- |
| Membro | Grau, grau ponderado, atividade recente, diversidade de grupos, centralidade e comunidade na projeção |
| Grupo | Grau, grau ponderado, centralidade e comunidade na projeção |
| Par membro–grupo | Afinidade do membro com a categoria, caminhos de comprimento três no bipartido e similaridade entre o grupo candidato e os grupos do histórico do membro |

No grafo bipartido, as vizinhanças imediatas de membro e grupo pertencem a tipos diferentes. Para Jaccard, comparar nós do mesmo tipo, por exemplo o grupo candidato e um grupo já frequentado, pelas respectivas listas de membros. Usar agregações sobre os grupos já frequentados para construir a variável do par. Recalcular graus, comunidades, transformações e similaridades com os dados disponíveis em cada corte.

### II.3 Embeddings e GNN

- **Embeddings estruturais.** Começar com SVD truncada da matriz bipartida esparsa. Membros e grupos passam a ter vetores no mesmo espaço latente. Explorar dimensão, esparsidade, cobertura e o efeito da popularidade. Usar similaridade cosseno e produto escalar do par como features do LightGBM.
- **Embeddings aprendidos.** Treinar GraphSAGE em PyTorch no bipartido, respeitando os tipos de nó e suas features iniciais. Explicar agregação de vizinhos e decodificação do par, com um exemplo pequeno antes do treino. Testar um decodificador supervisionado e a exportação dos embeddings para um LightGBM híbrido.
- **Comparabilidade.** Embeddings ajustados separadamente por corte podem ter eixos distintos. Priorizar similaridades calculadas dentro do mesmo espaço em cada corte. Só comparar coordenadas brutas entre cortes com um espaço compartilhado ou alinhamento validado. Para o híbrido, gerar features do treino com encoder ajustado em cortes anteriores ou por validação temporal fora da amostra, evitando reutilizar o rótulo do próprio par.
- **Escala.** Começar com matriz esparsa e amostragem de vizinhos, dimensionando subgrafos e lotes para a GPU de 8 GB. Registrar tempo, memória, cobertura dos embeddings e fallback para nós sem histórico.

### II.4 Experimentos e avaliação

| Experimento | Pergunta |
| --- | --- |
| Popularidade e afinidade por categoria | Quanto uma regra simples recupera sem ajuste supervisionado? |
| Filtragem colaborativa item–item | Quanto a sobreposição de membros ajuda a encontrar grupos próximos aos do histórico? |
| Regressão logística e LightGBM tabular | Quanto os atributos disponíveis no corte, a atividade e a popularidade explicam? |
| LightGBM tabular + features estruturais | Quanto centralidade, comunidades, caminhos e vizinhança acrescentam aos agregados básicos? |
| LightGBM tabular + embeddings estruturais | A representação latente ajuda com pares que têm poucos sinais explícitos? |
| LightGBM tabular + estrutura + embeddings | Os dois tipos de sinal se complementam? |
| Learning to Rank com LightGBM | Agrupar os pares por membro e corte e otimizar sua ordem melhora o Top 5 em relação à classificação binária? |
| GraphSAGE com decodificador e LightGBM híbrido com embeddings da GNN | Quanto a propagação acrescenta e qual forma de usar o embedding funciona melhor? |

Separar treino, validação, teste e OOT por data, conforme a cobertura. A janela de performance de cada partição deve estar madura antes do próximo corte usado para avaliação. Derivar features, comunidades, embeddings e arestas de propagação apenas do histórico disponível em $t$. As listas agregadas de todo o período ficam reservadas à exploração. Auditar também a disponibilidade temporal dos metadados, como contagem de membros.

Usar **Recall@5 e NDCG@5 por membro e corte** para medir recuperação e qualidade da ordem. Informar a população com pelo menos um vínculo futuro elegível usada nessas métricas e medir cobertura também no universo elegível à recomendação. Reportar Precision@5, Hit Rate@5, cobertura de membros e grupos e concentração das recomendações. Usar Average Precision e prevalência como diagnósticos complementares do score por par. Para comparar modelos de pontuação, fixar candidatos e períodos. Para comparar geradores de candidatos, manter o universo elegível de referência e contar os vínculos perdidos antes da pontuação. Resolver empates de forma determinística e reservar teste e OOT para a avaliação final.

Após o ranking, testar a reordenação por diversidade de categorias ou exposição de grupos menos populares, medindo o efeito sobre relevância e cobertura. Comparar resultados por atividade do membro e popularidade do grupo. Usar ablação, SHAP ou permutação para interpretar o incremento e registrar custo computacional. [Arquitetura de recomendação](https://developers.google.com/machine-learning/recommendation/overview/types)

### II.5 Aprendizados e extensões possíveis

| Pergunta | O que se aprende | Condição |
| --- | --- | --- |
| Prever o próximo evento de um grupo | Separar afinidade pelo grupo de disponibilidade do evento | Datas e conjunto de eventos candidatos conhecidos no corte |
| Prever retorno a um grupo já conhecido | Comparar recência, frequência e vizinhança na retenção | Janelas maduras e definição explícita de retorno |
| Prever volume futuro de interações por grupo | Testar regressão tabular versus features de rede em um target contínuo | Histórico suficiente por grupo e período |
| Avaliar recomendações para nós novos | Medir o valor de metadados, fallback de popularidade e inferência indutiva | Coortes novas com atributos disponíveis antes da primeira interação |
| Recomendar por segmentos de membros | Testar popularidade por cluster como baseline auxiliar ou analisar erros por segmento | Agrupar com histórico disponível no corte e aplicar uma regra de ranking dentro de cada segmento |
| Prever um único próximo grupo | Comparar classificação multiclasse com ranking numa tarefa de próximo item | Definir um único alvo por exemplo e desempatar interações simultâneas |

Essas extensões são hipóteses futuras. O projeto principal usa o mesmo target e protocolo em todos os experimentos.

## Organização das entregas

| Macrosseção | Notebook | Seções principais |
| --- | --- | --- |
| 0 · Exploração | `modelo_rede_relac_grafos.ipynb` | Inventário, variáveis, junções, qualidade e disponibilidade temporal |
| I · Introdução | Mesmo notebook | Exemplo manual, bipartido, projeções, conectividade, centralidades e comunidades |
| II · Projeto | Mesmo notebook | Target, candidatos, features, ranking Top 5, filtragem colaborativa, LightGBM, GraphSAGE, reordenação e avaliação |

`src/functions.py` será reutilizado para a modelagem tabular. Publicar exemplos com identificadores sintéticos e resultados agregados. A entrega inclui um notebook executável em ordem, snapshots reproduzíveis, auditoria temporal e comparação de rankings em candidatos equivalentes.
