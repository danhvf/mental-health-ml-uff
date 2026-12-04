# Saúde mental no setor de tecnologia
### Classificação supervisionada da busca por tratamento de saúde mental

**Daniel Fontoura** · Instituto de Computação — UFF · Introdução ao Aprendizado de Máquina para Saúde (2026.2)

[![Abrir no Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/danhvf/mental-health-ml-uff/blob/main/Projeto_Saude_Mental_ML.ipynb)

[Artigo científico (LaTeX atualizado)](artigo/main.tex) · [PDF da versão anterior](artigo/main.pdf) · [Código de modelagem](src/modeling.py) · [Resultados publicados](resultados/resultados.json) · [Dataset OSMI 2014](https://www.kaggle.com/datasets/osmi/mental-health-in-tech-survey)

## Estrutura do estudo e implementação

O README apresenta a fundamentação, a metodologia e a discussão dos resultados. O notebook contém a implementação reproduzível, com a mesma numeração de etapas. A sequência termina com a discussão das limitações, dos trabalhos futuros e das conclusões.

| Etapa | Células do Colab | Implementação e resultados |
|---|---|---|
| [00 — Motivação e trabalhos relacionados](#etapa-00) | 00.1–00.2 | Configuração do ambiente e carregamento do CSV |
| [01 — Dataset e EDA](#etapa-01) | 01.1–01.2 | Auditoria e gráficos |
| [02 — Cenários e pipeline](#etapa-02) | 02.1 | Features e partição |
| [03 — Treinamento](#etapa-03) | 03.1 | Tabela de seleção por CV |
| [04 — Avaliação](#etapa-04) | 04.1 | Métricas de teste |
| [05 — ROC e matrizes](#etapa-05) | 05.1 | Curvas e erros |
| [06 — Ablação](#etapa-06) | 06.1 | Comparação dos cenários |
| [07 — work_interfere](#etapa-07) | 07.1 | Tabela cruzada e ausências |
| [08 — Permutação](#etapa-08) | 08.1 | Importância dos atributos |
| [09 — Bootstrap](#etapa-09) | 09.1 | Intervalos de confiança |
| [10 — Curvas de aprendizagem](#etapa-10) | 10.1 | AUROC de treino e validação por tamanho amostral |
| [11 — Discussão e conclusão](#etapa-11) | 11.1 | Exportação dos resultados e encerramento |

<a name="etapa-00"></a>

## 00 — Motivação e pergunta de pesquisa

A saúde mental no setor de tecnologia envolve não apenas características individuais, mas também acesso a cuidados, benefícios oferecidos pelas empresas e percepções sobre a possibilidade de discutir dificuldades no trabalho.

A proposta inicial buscava responder:

> É possível prever a probabilidade de um profissional de tecnologia buscar tratamento para saúde mental a partir de características do seu ambiente de trabalho?

Durante a implementação, observamos que o dataset informa se a pessoa **já buscou tratamento**, sem estabelecer quando isso ocorreu em relação às características do trabalho. Podemos estimar a probabilidade de pertencer à classe autorrelatada, mas não validar uma previsão futura a partir deste recorte transversal.

Por isso, preservamos a motivação organizacional e refinamos o alcance da investigação.

**Pergunta principal:** em que medida características e percepções do ambiente de trabalho permitem distinguir retrospectivamente profissionais que declararam já ter buscado tratamento de saúde mental?

**Pergunta complementar:** quanto a inclusão de informações pessoais e familiares melhora essa discriminação, e quanto do ganho adicional está associado à variável `work_interfere`?

**Implementação no Colab — 00.1 e 00.2:** configuração do ambiente, disponibilização do CSV e importação das bibliotecas.

O propósito é acadêmico: investigar associações preditivas e discutir potenciais barreiras organizacionais ao cuidado. Não se pretende diagnosticar transtornos, estimar risco clínico futuro ou classificar funcionários para decisões de RH.

### Trabalhos relacionados

As revisões de [McGrath et al. (2023)](https://doi.org/10.3390/ijerph20085548) e [Toth et al. (2023)](https://doi.org/10.1136/bmjopen-2022-067126) fundamentam a investigação de suporte, comunicação e estigma no trabalho. Dois estudos computacionais aproximam essa discussão da tarefa de classificação.

**[Chung e Teo (2023)](https://doi.org/10.1186/s40708-022-00180-6)** utilizaram a OSMI 2014 e o mesmo alvo `treatment`. Selecionaram oito atributos, incluindo `work_interfere`, cujas ausências foram substituídas por "Don't know". O Gradient Boosting obteve a maior acurácia final (88,80%); a Regressão Logística alcançou 84,00%, com recall de 87,88%. Embora os autores discutam potencial diagnóstico, o alvo registra busca por tratamento, não a presença de um transtorno.

**[Pendyala e Kim (2024)](https://doi.org/10.3390/electronics13061025)** descrevem experimentos com a OSMI 2014, definindo o alvo em termos de diagnóstico autorrelatado. Com SHAP e LIME, identificaram contribuições contraintuitivas de categorias de interferência no trabalho, mesmo em modelos com boas métricas. Concluíram que a avaliação deve incluir explicações sobre as informações utilizadas nas previsões. A descrição do alvo não coincide com a coluna `treatment` do CSV utilizado neste projeto; por isso, a comparação é metodológica, não uma equivalência de desfechos.

### Comparação direta

| Aspecto | Chung e Teo (2023) | Pendyala e Kim (2024) | Presente estudo |
|---|---|---|---|
| Objetivo | Comparar classificadores | Examinar confiabilidade e explicabilidade | Avaliar o sinal organizacional e a contribuição individual |
| Alvo | `treatment`, interpretado como problema mental | Diagnóstico, segundo o artigo | Histórico autorrelatado de tratamento |
| Avaliação | Acurácia; CV de 10 folds repetida 14 vezes | Divisão 70/30; SHAP e LIME | Divisão 80/20; CV de 5 folds; AUROC, ablação e permutação |
| Achado principal | Gradient Boosting: 88,80% de acurácia | Métricas altas podem coexistir com atribuições contraintuitivas | AUROC: 0,698 (A), 0,758 (ablação), 0,898 (B) |

A Regressão Logística de Chung e Teo apresentou acurácia de 84,00%, próxima dos 83,73% do cenário B deste estudo. Essa proximidade é descritiva: atributos, pré-processamento, partições e protocolos diferem, e não permitem estabelecer superioridade. Não se deve comparar diretamente a acurácia de um artigo com a AUROC de outro.

A contribuição específica deste estudo é separar as variáveis organizacionais das individuais, reajustar o modelo sem `work_interfere` e investigar sua não resposta. Os achados complementam a preocupação de Pendyala e Kim com a confiabilidade das métricas, sem demonstrar novidade absoluta ou replicação dos resultados daqueles autores.

<a name="etapa-01"></a>

## 01 — Dataset e análise exploratória

**OSMI Mental Health in Tech Survey (2014)** — pesquisa voluntária, de corte transversal, sobre experiências de saúde mental no setor de tecnologia. Cada linha representa uma resposta ao questionário.

**Implementação no Colab — 01.1 e 01.2:** Auditoria do dataset e gráficos de distribuição do alvo e dados ausentes.

### Caracterização da amostra

| Característica | Valor |
|---|---:|
| Registros | 1.259 |
| Colunas originais | 27 |
| `treatment=Yes` | 637 (50,6%) |
| `treatment=No` | 622 (49,4%) |
| Idades fora da faixa adotada | 8 |
| Respostas distintas de gênero | 49 |
| Ausências em `work_interfere` | 264 |

A classe positiva indica busca anterior por tratamento, **não prevalência de doença mental**. O equilíbrio do alvo não exigiu reamostragem artificial, mas não elimina o viés de seleção da pesquisa.

<a name="etapa-02"></a>

## 02 — Cenários, partição e pipeline

Para preservar a pergunta original, investigamos primeiro o cenário exclusivamente organizacional. Depois ampliamos o conjunto de preditores e avaliamos a retirada de uma variável potencialmente problemática.

| Cenário | Preditores | Objetivo |
|---|---:|---|
| A — Organizacional | 18 | Responder à pergunta principal |
| B — Ampliado | 22 | Avaliar ganho das informações individuais |
| Ablação de B | 21 | Investigar o desempenho sem `work_interfere` |

As variáveis de A incluem benefícios (`benefits`), conhecimento das opções de cuidado (`care_options`), programas de bem-estar, trabalho remoto, percepção de consequências e abertura para conversar com colegas ou supervisores. B acrescenta idade, gênero agrupado, histórico familiar e interferência percebida da condição mental no trabalho. A ablação usa regressão logística e mantém as demais 21 variáveis.

<details>
<summary>Lista completa de preditores</summary>

**A (18):** `self_employed`, `no_employees`, `remote_work`, `tech_company`, `benefits`, `care_options`, `wellness_program`, `seek_help`, `anonymity`, `leave`, `mental_health_consequence`, `phys_health_consequence`, `coworkers`, `supervisor`, `mental_health_interview`, `phys_health_interview`, `mental_vs_physical`, `obs_consequence`.

**B:** A + `Age`, `Gender_group`, `family_history`, `work_interfere`.

**Ablação:** B sem `work_interfere`.

</details>

### Pré-processamento

- Alvo binário: Yes = 1; No = 0.
- Idades fora de 18–90 anos são marcadas como ausentes; nenhum respondente é excluído. Imputação por mediana e padronização numérica no pipeline.
- Gênero: agrupamento conservador das respostas textuais; categorias ambíguas não são adivinhadas.
- Categóricas: ausências recebem a categoria `Não informado`; One-Hot Encoding transforma categorias em indicadores binários.
- Excluímos `Timestamp`, `Country`, `state`, `comments` e o gênero textual bruto dos preditores.

A mediana, a padronização e as categorias do encoder são ajustadas **somente nos dados de treino de cada fold**. Isso evita contaminação técnica entre treino e teste. Não resolve, por si só, problemas semânticos das variáveis ou de temporalidade.

**Implementação no Colab — 02.1:** Seleção dos atributos, partição estratificada e estrutura do pipeline.

### Partição dos dados

Os três cenários compartilham a mesma partição. Assim a comparação não é influenciada pela troca dos registros de teste. O pipeline exibido ainda não foi ajustado nessa etapa.

<a name="etapa-03"></a>

## 03 — Treinamento e seleção por validação cruzada

O problema é de classificação binária supervisionada. Para cada respondente, temos um vetor de características $x_i$ e um alvo $y_i$ igual a zero ou um. O modelo estima um score probabilístico $\hat p_i=P(y_i=1\mid x_i)$ e classifica como positivo se $\hat p_i\geq 0{,}5$.

Na regressão logística, a função sigmoide transforma uma combinação ponderada de atributos em um valor entre zero e um:

$$\hat p_i = \frac{1}{1+e^{-(\beta_0+\beta^\top x_i)}}$$

| Algoritmo | Como funciona |
|---|---|
| DummyClassifier (prior) | Referência sem aprender relações entre features e alvo |
| Regressão Logística | Aprende pesos regularizados para combinar atributos |
| Árvore de Decisão | Divide registros sucessivamente por critérios de impureza |
| Random Forest | Agrega probabilidades de múltiplas árvores treinadas com aleatoriedade |

### Protocolo

**1.259 respostas → treino (1.007) + teste reservado (252)**

- Partição estratificada 80/20, semente 42; 509 positivos no treino e 128 no teste.
- No treino, validação cruzada estratificada com cinco folds: quatro para ajuste, um para validação, alternando a partição.
- GridSearchCV escolhe hiperparâmetros por AUROC média de validação.
- Escolha do algoritmo pela mesma métrica, seguida de avaliação no teste reservado.
- Limiar de classificação fixo de 0,50.

<details>
<summary>Hiperparâmetros pesquisados</summary>

| Modelo | Grade |
|---|---|
| Regressão Logística | C: 0,1; 1; 10; class_weight=None |
| Árvore | max_depth: 3, 5, 8; min_samples_leaf=5 |
| Random Forest | max_depth: 6, 12, None; min_samples_leaf=2; n_estimators=180 fixo |

C é o inverso da intensidade da regularização. A Random Forest utiliza 180 árvores em todas as configurações da busca.

</details>

**Implementação no Colab — 03.1:** Treinamento, ajuste de hiperparâmetros e seleção dos modelos por validação cruzada.

### Seleção dos modelos

A regressão logística foi selecionada nos dois cenários do experimento publicado. A e B tiveram AUROCs médias de validação de aproximadamente 0,692 e 0,899, respectivamente. A vantagem sobre a Random Forest foi marginal; isso não demonstra superioridade estatística. A ablação também é ajustada com regressão logística nesta etapa, sem consultar o teste.

<a name="etapa-04"></a>

## 04 — Avaliação no teste e métricas

| Métrica | O que responde |
|---|---|
| AUROC (principal) | O modelo tende a ordenar um positivo acima de um negativo? Considera diferentes limiares. |
| AP (coluna AUPRC do projeto) | Como se comporta a relação entre precisão e recall em diferentes limiares? Average precision, resumo da curva precisão-recall. |
| Acurácia | Qual a proporção total de classificações corretas? |
| Precisão | Entre os classificados Yes, quantos realmente declararam Yes? |
| Recall | Entre os que declararam Yes, quantos foram identificados? |
| F1 | Qual o equilíbrio harmônico entre precisão e recall? |

A AUROC não é acurácia nem mede calibração das probabilidades. A matriz de confusão detalha os acertos e erros em um limiar específico.

**Implementação no Colab — 04.1:** Avaliação do baseline e dos seis modelos no conjunto de teste.

### Resultados no conjunto de teste

| Cenário | Algoritmo selecionado | AUROC | Acurácia | Precisão | Recall | F1 |
|---|---|---:|---:|---:|---:|---:|
| A | Regressão Logística | **0,698** | 0,663 | 0,675 | 0,648 | 0,661 |
| B | Regressão Logística | **0,898** | 0,837 | 0,832 | 0,852 | 0,842 |

A regressão logística foi selecionada nos dois cenários, com vantagem marginal sobre a Random Forest na validação cruzada. No teste de A, a floresta obteve AUROC de 0,708; isso não justifica trocar a seleção retrospectivamente. Não demonstramos superioridade estatística de uma arquitetura.

<a name="etapa-05"></a>

## 05 — Curvas ROC e matrizes de confusão

A curva ROC relaciona a sensibilidade à taxa de falsos positivos ao variar o limiar. A diagonal representa discriminação aleatória (AUROC 0,50). A matriz de confusão mostra os acertos e erros no limiar fixo de 0,50.

**Implementação no Colab — 05.1:** Curvas ROC e matrizes de confusão dos modelos selecionados.

### Análise dos erros

No modelo A, 83 verdadeiros positivos e 84 verdadeiros negativos correspondem a 167 acertos em 252 registros (66,3%). Os 45 falsos negativos são respondentes que declararam Yes, mas foram classificados No; não são pacientes cujo transtorno deixou de ser detectado.

No cenário B, foram 109 verdadeiros positivos, 102 verdadeiros negativos, 22 falsos positivos e 19 falsos negativos. A melhora na classificação observada no teste motiva a investigação da contribuição dos preditores adicionais.

<a name="etapa-06"></a>

## 06 — Comparação dos cenários e ablação

Para investigar o ganho do cenário ampliado, comparamos A, B e a versão de B sem `work_interfere`. A ablação consiste em retirar uma característica, reajustar o modelo e observar a mudança de desempenho.

**Implementação no Colab — 06.1:** Comparação das métricas nos três cenários e análise de ablação.

### Resultados da ablação

O desempenho moderado de A responde à pergunta organizacional. O grande aumento de AUROC em B motivou uma investigação adicional.

| Configuração | AUROC | F1 |
|---|---:|---:|
| A — 18 organizacionais | 0,698 | 0,661 |
| B sem work_interfere — 21 atributos | 0,758 | 0,710 |
| B completo — 22 atributos | 0,898 | 0,842 |

O ganho descritivo é de cerca de 0,060 ao adicionar idade, gênero e histórico familiar, e de 0,139 ao adicionar a variável condicional. Os modelos são reajustados sem a variável na ablação, portanto essas diferenças não constituem decomposição causal.

<a name="etapa-07"></a>

## 07 — Investigação de work_interfere

**O que é work_interfere?** A pergunta indaga se uma condição de saúde mental, caso exista, interfere no trabalho. Não pergunta se o trabalho causa o transtorno ou a busca por tratamento.

**Implementação no Colab — 07.1:** Tabela cruzada de `work_interfere` com `treatment` e distribuição das respostas ausentes.

### Associação com o histórico de tratamento

Dos 264 registros sem resposta:

- 260 declararam No em treatment (98,5%).
- 4 declararam Yes (1,5%).

O padrão de ausência é informativo. A codificação permite ao algoritmo explorar esse sinal, que pode funcionar como atalho associativo. Não sabemos por que cada indivíduo deixou a pergunta em branco.

A AUROC de B não é fictícia, mas responde a uma tarefa ampliada e não deve ser interpretada como desempenho das variáveis organizacionais isoladamente.

<a name="etapa-08"></a>

## 08 — Importância por permutação

Embaralhamos uma coluna de cada vez no teste e medimos a queda média da AUROC (12 repetições). Quanto maior a queda, mais o modelo depende daquela informação neste conjunto.

**Implementação no Colab — 08.1:** Importância dos atributos por permutação nos cenários A e B.

### Resultados da importância por permutação

No cenário A, destacam-se `care_options` (0,0692) e `benefits` (0,0308). Em B, `work_interfere` domina com queda média de 0,2550. Esses valores não são percentuais de risco nem estimativas causais.

<a name="etapa-09"></a>

## 09 — Incerteza — bootstrap

Reamostramos os registros do teste com reposição 1.000 vezes. A diferença usa os mesmos índices para os dois modelos (bootstrap pareado). Os intervalos são condicionais aos modelos treinados e ao único teste, sem capturar toda a incerteza da seleção e treinamento.

**Implementação no Colab — 09.1:** Visualização da AUROC e dos intervalos de confiança de A, B e da diferença pareada B − A. Os pontos representam as estimativas no teste e as barras horizontais indicam os limites do IC95%.

### Intervalos de confiança

| Estimativa | IC95% bootstrap exploratório |
|---|---|
| AUROC A = 0,698 | [0,629; 0,763] |
| AUROC B = 0,898 | [0,858; 0,933] |
| Diferença B − A = 0,200 | [0,134; 0,263] |

Os intervalos dizem respeito ao desempenho neste conjunto de teste, condicionado ao ajuste realizado. Não substituem validação externa nem demonstram que o modelo seria adequado para decisões clínicas.

<a name="etapa-10"></a>

## 10 — Curvas de aprendizagem

As curvas de aprendizagem avaliam como o desempenho dos modelos selecionados varia conforme aumenta a quantidade de registros disponíveis para treinamento. A AUROC é calculada tanto nos dados de treino quanto nos folds de validação, sem utilizar o conjunto de teste.

**Implementação no Colab — 10.1:** Curvas de aprendizagem dos cenários A e B.

A comparação entre as curvas permite investigar se o modelo apresenta dificuldades de generalização. Uma diferença persistente entre treino e validação pode indicar sobreajuste, enquanto a estabilização da validação pode sugerir ganhos limitados com o aumento da amostra. Esses gráficos são diagnósticos de aprendizagem e não comprovam ausência de sobreajuste. O eixo horizontal representa quantidade de exemplos, não épocas de treinamento.

<a name="etapa-11"></a>

## 11 — Discussão e conclusão

**Implementação no Colab — 11.1:** Exportação das métricas e dos resultados agregados para reprodução das tabelas do artigo.

### Limitações do estudo

A principal limitação é o desenho transversal da pesquisa. As características do ambiente de trabalho e o histórico de busca por tratamento foram registrados no mesmo questionário, sem informações suficientes para estabelecer qual ocorreu primeiro. Por exemplo, pessoas que já buscaram tratamento podem conhecer melhor os benefícios oferecidos pela empresa. Portanto, as associações identificadas não permitem inferir causalidade nem validar a previsão de uma busca futura por tratamento.

A amostra também é voluntária, não probabilística e foi coletada em 2014, com predomínio de respondentes dos Estados Unidos. As respostas são autorrelatadas, parte das variáveis organizacionais representa percepções individuais e o agrupamento de gênero reduz a diversidade das respostas originais. A ausência de um identificador individual impede confirmar se houve respostas duplicadas.

Por fim, a avaliação foi realizada em um conjunto de teste interno à própria pesquisa, sem validação externa ou avaliação de calibração. Os intervalos de confiança são exploratórios e não incorporam toda a incerteza do treinamento e da seleção dos modelos. A variável condicional `work_interfere` exemplifica como a proximidade de um preditor com o desfecho pode elevar o desempenho sem ampliar, na mesma proporção, a capacidade de responder à pergunta original.

### Trabalhos futuros

Para investigar a pergunta original em sua dimensão temporal, seria necessário um estudo longitudinal prospectivo. As características organizacionais, pessoais e o histórico de saúde mental seriam registrados em um momento inicial, e os mesmos participantes seriam acompanhados para identificar novos episódios de busca por tratamento. Assim, seria possível avaliar se informações disponíveis antes do desfecho ajudam a prever sua ocorrência posterior.

A validação em outras populações e períodos, a avaliação de calibração e a análise de subgrupos com amostras adequadas também contribuiriam para verificar a generalização. Mesmo com acompanhamento longitudinal, a demonstração de efeitos causais exigiria um desenho de pesquisa apropriado.

### Conclusão

A proposta inicial investigava se características do ambiente de trabalho permitiriam prever a probabilidade de um profissional buscar tratamento de saúde mental no futuro. Entretanto, a principal limitação identificada durante a implementação foi o desenho transversal da OSMI 2014: o questionário registra se o respondente já buscou tratamento, mas não informa quando essa busca ocorreu em relação às características do trabalho. Assim, não é possível determinar se os atributos observados antecederam o desfecho, nem validar uma previsão futura com os dados disponíveis.

Essa limitação motivou a reformulação da pergunta de pesquisa, preservando o foco organizacional: em que medida características e percepções do ambiente de trabalho permitem distinguir profissionais que declararam já ter buscado tratamento de saúde mental? A classificação retrospectiva permite investigar essa associação com o desfecho efetivamente registrado, sem atribuir ao modelo uma capacidade de previsão temporal que não foi avaliada.

Os resultados indicam que **as características e percepções organizacionais apresentam capacidade discriminativa moderada**, com AUROC de 0,698 no cenário A. A inclusão de idade, gênero e histórico familiar elevou a AUROC para 0,758. O cenário ampliado completo alcançou 0,898, mas a análise de ablação indica que grande parte desse ganho está associada à variável `work_interfere`. A natureza condicional da pergunta e seu padrão de respostas ausentes ajudam a compreender esse resultado, embora suas contribuições não tenham sido isoladas separadamente.

Dessa forma, o cenário organizacional responde mais diretamente à pergunta principal, enquanto os cenários ampliados evidenciam o valor informacional dos atributos individuais e os cuidados necessários na sua seleção. Os resultados sustentam associações preditivas na amostra estudada, mas não estabelecem causalidade, não identificam transtornos mentais e não validam uma previsão futura de busca por tratamento. O modelo não se destina a decisões individuais de RH.

**A contribuição central do estudo é demonstrar que o aumento do desempenho de um modelo de Machine Learning precisa ser interpretado em relação à natureza das variáveis e à pergunta científica que motivou sua construção.**

---

## Reprodutibilidade e execução

### Google Colab

1. Baixe o arquivo original `survey.csv` na [página do Kaggle](https://www.kaggle.com/datasets/osmi/mental-health-in-tech-survey).
2. Abra o [notebook no Colab](https://colab.research.google.com/github/danhvf/mental-health-ml-uff/blob/main/Projeto_Saude_Mental_ML.ipynb).
3. Conecte o ambiente Python (CPU é suficiente). Execute a etapa 00 e selecione o CSV quando solicitado.
4. A execução sequencial das etapas 01–11 reproduz a análise completa. Os gráficos e métricas serão calculados novamente. As versões das bibliotecas são impressas no início; pequenas diferenças numéricas podem ocorrer em ambientes diferentes.

O CSV bruto permanece fora do GitHub, pois contém texto livre potencialmente sensível. O notebook não exibe comentários ou respostas individuais. O notebook baixa apenas o módulo de modelagem de um commit fixo do próprio repositório.

### Execução local

```bash
python -m venv .venv
# Windows: .venv\Scripts\Activate.ps1
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
# Coloque survey.csv em data/survey.csv
jupyter notebook Projeto_Saude_Mental_ML.ipynb
```

Execute a partir da raiz do repositório. Para regenerar as tabelas e macros do artigo após executar todas as etapas:

```bash
python artigo/atualizar_resultados.py
```

### Arquivos e reprodutibilidade

- [Notebook executável](Projeto_Saude_Mental_ML.ipynb): demonstração prática.
- [Implementação](src/modeling.py) e [testes](tests/test_pipeline.py): pipeline e verificações unitárias.
- [Métricas completas](resultados/metricas_modelos.csv) e [resultados JSON](resultados/resultados.json): resultados do experimento publicado.
- [Figuras](artigo/figuras/): gráficos gerados pelo notebook.
- [Artigo LaTeX](artigo/main.tex) e [bibliografia](artigo/referencias.bib).

## Referências

- Open Sourcing Mental Illness. *Mental Health in Tech Survey* (2014). https://www.kaggle.com/datasets/osmi/mental-health-in-tech-survey
- Chung, J.; Teo, J. (2023). *Single classifier vs. ensemble machine learning approaches for mental health prediction*. https://doi.org/10.1186/s40708-022-00180-6
- Pendyala, V.; Kim, H. (2024). *Assessing the Reliability of Machine Learning Models Applied to the Mental Health Domain Using Explainable AI*. https://doi.org/10.3390/electronics13061025
- Toth et al. (2023). *Evidence for the effectiveness of interventions to reduce mental health related stigma in the workplace: a systematic review*. https://doi.org/10.1136/bmjopen-2022-067126
- McGrath et al. (2023). *Disclosure of Mental Health Problems or Suicidality at Work: A Systematic Review*. https://doi.org/10.3390/ijerph20085548
- Collins et al. (2024). *TRIPOD+AI Statement*. https://doi.org/10.1136/bmj-2023-078378
- Pedregosa et al. (2011). *Scikit-learn: Machine Learning in Python*. https://jmlr.org/papers/v12/pedregosa11a.html
- Bibliografia completa em `artigo/referencias.bib`.
