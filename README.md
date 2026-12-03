# Saúde mental no setor de tecnologia
### Classificação supervisionada da busca por tratamento de saúde mental

**Daniel Fontoura** · Instituto de Computação — UFF · Introdução ao Aprendizado de Máquina para Saúde (2026.2)

[![Abrir no Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/danhvf/mental-health-ml-uff/blob/main/Projeto_Saude_Mental_ML.ipynb)

[Artigo científico (PDF)](artigo/main.pdf) · [Código de modelagem](src/modeling.py) · [Resultados publicados](resultados/resultados.json) · [Dataset OSMI 2014](https://www.kaggle.com/datasets/osmi/mental-health-in-tech-survey)

## Como apresentar (leitura intercalada com execução)

Os dois arquivos têm agora a **mesma numeração de 00 a 12**. No README, leia a seção até o aviso **EXECUTAR NO COLAB**; no notebook, localize a etapa de mesmo número e rode apenas as células indicadas. Volte ao README para ler **Após a execução — interpretar**. Não avance ao resultado seguinte antes de demonstrá-lo.

**Antes de apresentar:** deixe as duas abas abertas, prepare o CSV e execute 00.1 e 00.2. As etapas 01–09 formam a demonstração científica; 10 encerra e exporta os resultados. As etapas 11–12 são apoio, se houver tempo ou perguntas.

| README | Colab | Momento de retorno |
|---|---|---|
| [00 — Abertura](#etapa-00) | 00.1–00.2 (preparação) | Ambiente e CSV prontos |
| [01 — Dataset e EDA](#etapa-01) | 01.1–01.2 | Auditoria e gráficos |
| [02 — Cenários e pipeline](#etapa-02) | 02.1 | Features e partição |
| [03 — Treinamento](#etapa-03) | 03.1 | Tabela de seleção por CV |
| [04 — Avaliação](#etapa-04) | 04.1 | Métricas de teste |
| [05 — ROC e matrizes](#etapa-05) | 05.1 | Curvas e erros |
| [06 — Ablação](#etapa-06) | 06.1 | Comparação dos cenários |
| [07 — work_interfere](#etapa-07) | 07.1 | Tabela cruzada e ausências |
| [08 — Permutação](#etapa-08) | 08.1 | Importância dos atributos |
| [09 — Bootstrap](#etapa-09) | 09.1 | Intervalos de confiança |
| [10 — Conclusão e exportação](#etapa-10) | 10.1 | Arquivos gerados |
| [11 — Curvas de aprendizagem](#etapa-11) | 11.1–11.2 | Complementar |
| [12 — Subgrupos por país](#etapa-12) | 12.1 | Complementar |

<a name="etapa-00"></a>

## 00 — Abertura, motivação e preparação

> **Antes de começar a falar:** execute 00.1 (upload do survey.csv e módulo) e 00.2 (bibliotecas e versões) no Colab. Confirme que não houve erro. Não execute as próximas etapas ainda.

### Abertura — ler no README

A saúde mental no setor de tecnologia envolve não apenas características individuais, mas também acesso a cuidados, benefícios oferecidos pelas empresas e percepções sobre a possibilidade de discutir dificuldades no trabalho.

A proposta inicial buscava responder:

> É possível prever a probabilidade de um profissional de tecnologia buscar tratamento para saúde mental a partir de características do seu ambiente de trabalho?

Durante a implementação, observamos que o dataset informa se a pessoa **já buscou tratamento**, sem estabelecer quando isso ocorreu em relação às características do trabalho. Podemos estimar a probabilidade de pertencer à classe autorrelatada, mas não validar uma previsão futura a partir deste recorte transversal.

Por isso, preservamos a motivação organizacional e refinamos o alcance da investigação.

**Pergunta principal:** em que medida características e percepções do ambiente de trabalho permitem distinguir retrospectivamente profissionais que declararam já ter buscado tratamento de saúde mental?

**Pergunta complementar:** quanto a inclusão de informações pessoais e familiares melhora essa discriminação, e quanto do ganho adicional está associado à variável `work_interfere`?

O propósito é acadêmico: investigar associações preditivas e discutir potenciais barreiras organizacionais ao cuidado. Não se pretende diagnosticar transtornos, estimar risco clínico futuro ou classificar funcionários para decisões de RH.

**Transição:** definida a pergunta, vamos conhecer a base que permite investigá-la.

<a name="etapa-01"></a>

## 01 — Dataset e análise exploratória

**OSMI Mental Health in Tech Survey (2014)** — pesquisa voluntária, de corte transversal, sobre experiências de saúde mental no setor de tecnologia. Cada linha representa uma resposta ao questionário.

> **EXECUTAR NO COLAB — 01.1 e 01.2.** Rode somente a(s) célula(s) indicada(s), aguarde a saída e observe a quantidade de registros, as classes do target, a auditoria de idade e gênero e os gráficos de distribuição e ausências. Em seguida, volte a este ponto do README.

### Após a execução — interpretar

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

**Transição:** com a base caracterizada, vamos definir quais informações entram em cada experimento.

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

> **EXECUTAR NO COLAB — 02.1.** Rode somente a(s) célula(s) indicada(s), aguarde a saída e observe as listas de atributos, os 1.007 registros de treino e 252 de teste, o pipeline e a grade da regressão logística. Em seguida, volte a este ponto do README.

### Após a execução — interpretar

Os três cenários compartilham a mesma partição. Assim a comparação não é influenciada pela troca dos registros de teste. O pipeline exibido ainda não foi ajustado nessa etapa.

**Transição:** agora vamos treinar os classificadores e escolher os hiperparâmetros sem usar o teste.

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

C é o inverso da intensidade da regularização. As curvas complementares variam o número de árvores separadamente, não na seleção principal.

</details>

> **EXECUTAR NO COLAB — 03.1.** Rode somente a(s) célula(s) indicada(s), aguarde a saída e observe as AUROCs de validação, os hiperparâmetros e o modelo selecionado em cada cenário. Em seguida, volte a este ponto do README.

Enquanto o treinamento executa, explique a diferença entre regressão logística, árvore de decisão e Random Forest e por que o teste permanece reservado. Não apresente resultados de teste ainda.

### Após a execução — interpretar

A regressão logística foi selecionada nos dois cenários do experimento publicado. A e B tiveram AUROCs médias de validação de aproximadamente 0,692 e 0,899, respectivamente. A vantagem sobre a Random Forest foi marginal; isso não demonstra superioridade estatística. A ablação também é ajustada com regressão logística nesta etapa, sem consultar o teste.

**Transição:** modelos escolhidos, podemos finalmente avaliar os registros reservados.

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

> **EXECUTAR NO COLAB — 04.1.** Rode somente a(s) célula(s) indicada(s), aguarde a saída e observe a referência Dummy e a tabela dos seis modelos com as métricas de validação e teste. Em seguida, volte a este ponto do README.

### Após a execução — interpretar

| Cenário | Algoritmo selecionado | AUROC | Acurácia | Precisão | Recall | F1 |
|---|---|---:|---:|---:|---:|---:|
| A | Regressão Logística | **0,698** | 0,663 | 0,675 | 0,648 | 0,661 |
| B | Regressão Logística | **0,898** | 0,837 | 0,832 | 0,852 | 0,842 |

A regressão logística foi selecionada nos dois cenários, com vantagem marginal sobre a Random Forest na validação cruzada. No teste de A, a floresta obteve AUROC de 0,708; isso não justifica trocar a seleção retrospectivamente. Não demonstramos superioridade estatística de uma arquitetura.

**Transição:** a tabela resume o desempenho; agora vamos visualizar a discriminação e os tipos de erro.

<a name="etapa-05"></a>

## 05 — Curvas ROC e matrizes de confusão

A curva ROC relaciona a sensibilidade à taxa de falsos positivos ao variar o limiar. A diagonal representa discriminação aleatória (AUROC 0,50). A matriz de confusão mostra os acertos e erros no limiar fixo de 0,50.

> **EXECUTAR NO COLAB — 05.1.** Rode somente a(s) célula(s) indicada(s), aguarde a saída e observe os gráficos de AUROC por algoritmo, as curvas ROC dos selecionados e as duas matrizes de confusão. Em seguida, volte a este ponto do README.

### Após a execução — interpretar

No modelo A, 83 verdadeiros positivos e 84 verdadeiros negativos correspondem a 167 acertos em 252 registros (66,3%). Os 45 falsos negativos são respondentes que declararam Yes, mas foram classificados No; não são pacientes cujo transtorno deixou de ser detectado.

No cenário B, foram 109 verdadeiros positivos, 102 verdadeiros negativos, 22 falsos positivos e 19 falsos negativos. A melhora na classificação é real no teste, mas ainda precisamos entender de onde vem esse ganho.

**Transição:** vamos comparar os cenários mantendo os registros de teste iguais.

<a name="etapa-06"></a>

## 06 — Comparação dos cenários e ablação

Para investigar o ganho do cenário ampliado, comparamos A, B e a versão de B sem `work_interfere`. A ablação consiste em retirar uma característica, reajustar o modelo e observar a mudança de desempenho.

> **EXECUTAR NO COLAB — 06.1.** Rode somente a(s) célula(s) indicada(s), aguarde a saída e observe a tabela de métricas dos três cenários e o gráfico de AUROC com as diferenças de desempenho. Em seguida, volte a este ponto do README.

### Após a execução — interpretar

O desempenho moderado de A responde à pergunta organizacional. O grande aumento de AUROC em B motivou uma investigação adicional.

| Configuração | AUROC | F1 |
|---|---:|---:|
| A — 18 organizacionais | 0,698 | 0,661 |
| B sem work_interfere — 21 atributos | 0,758 | 0,710 |
| B completo — 22 atributos | 0,898 | 0,842 |

O ganho descritivo é de cerca de 0,060 ao adicionar idade, gênero e histórico familiar, e de 0,139 ao adicionar a variável condicional. Os modelos são reajustados sem a variável na ablação, portanto essas diferenças não constituem decomposição causal.

**Transição:** o salto adicional associado a uma única variável é expressivo. Vamos investigar sua origem no questionário.

<a name="etapa-07"></a>

## 07 — Investigação de work_interfere

**O que é work_interfere?** A pergunta indaga se uma condição de saúde mental, caso exista, interfere no trabalho. Não pergunta se o trabalho causa o transtorno ou a busca por tratamento.

> **EXECUTAR NO COLAB — 07.1.** Rode somente a(s) célula(s) indicada(s), aguarde a saída e observe a tabela cruzada de work_interfere com treatment e a barra que mostra a composição das respostas ausentes. Em seguida, volte a este ponto do README.

### Após a execução — interpretar

Dos 264 registros sem resposta:

- 260 declararam No em treatment (98,5%).
- 4 declararam Yes (1,5%).

O padrão de ausência é informativo. A codificação permite ao algoritmo explorar esse sinal, que pode funcionar como atalho associativo. Não sabemos por que cada indivíduo deixou a pergunta em branco.

A AUROC de B não é fictícia, mas responde a uma tarefa ampliada e não deve ser interpretada como desempenho das variáveis organizacionais isoladamente.

**Transição:** agora verificamos se essa dependência aparece também na importância dos preditores.

<a name="etapa-08"></a>

## 08 — Importância por permutação

Embaralhamos uma coluna de cada vez no teste e medimos a queda média da AUROC (12 repetições). Quanto maior a queda, mais o modelo depende daquela informação neste conjunto.

> **EXECUTAR NO COLAB — 08.1.** Rode somente a(s) célula(s) indicada(s), aguarde a saída e observe os gráficos de queda média de AUROC ao permutar cada atributo em A e B. Em seguida, volte a este ponto do README.

### Após a execução — interpretar

No cenário A, destacam-se `care_options` (0,0692) e `benefits` (0,0308). Em B, `work_interfere` domina com queda média de 0,2550. Esses valores não são percentuais de risco nem estimativas causais.

**Transição:** conhecemos os resultados e as variáveis relevantes; falta examinar a incerteza das métricas.

<a name="etapa-09"></a>

## 09 — Incerteza — bootstrap

Reamostramos os registros do teste com reposição 1.000 vezes. A diferença usa os mesmos índices para os dois modelos (bootstrap pareado). Os intervalos são condicionais aos modelos treinados e ao único teste, sem capturar toda a incerteza da seleção e treinamento.

> **EXECUTAR NO COLAB — 09.1.** Rode somente a(s) célula(s) indicada(s), aguarde a saída e observe os intervalos de confiança exploratórios de A, B e da diferença pareada. Em seguida, volte a este ponto do README.

### Após a execução — interpretar

| Estimativa | IC95% bootstrap exploratório |
|---|---|
| AUROC A = 0,698 | [0,629; 0,763] |
| AUROC B = 0,898 | [0,858; 0,933] |
| Diferença B − A = 0,200 | [0,134; 0,263] |

Os intervalos dizem respeito ao desempenho neste conjunto de teste, condicionado ao ajuste realizado. Não substituem validação externa nem demonstram que o modelo seria adequado para decisões clínicas.

**Transição:** com as evidências apresentadas, podemos responder às perguntas iniciais.

<a name="etapa-10"></a>

## 10 — Conclusões, próximos passos e exportação

**Resposta à pergunta principal:** na amostra OSMI 2014, características e percepções do trabalho têm capacidade discriminativa moderada para classificar retrospectivamente o histórico de busca por tratamento (AUROC 0,698).

**Resposta complementar:** informações pessoais e familiares acrescentaram sinal (0,758 sem work_interfere). O desempenho de 0,898 no cenário completo depende fortemente da pergunta condicional e do seu padrão de ausência.

**Limites:** amostragem voluntária e não representativa, autorrelato, dados transversais de 2014, possível causalidade reversa, ausência de identificador para verificar respostas duplicadas e falta de validação externa. Parte das variáveis organizacionais mede percepções, não políticas auditadas. Não há evidência de causalidade, diagnóstico ou previsão futura validada. Não utilizar para decisões individuais de RH.

**Evolução da proposta inicial:** para estudar a busca futura por tratamento, seria necessário um desenho longitudinal: medir características e histórico inicial em t0, acompanhar novos episódios de busca por tratamento em t1 e validar o modelo em outras populações e períodos. Mesmo nesse desenho, causalidade exigiria investigação adicional.

A principal contribuição do trabalho é mostrar que melhorar métricas não equivale automaticamente a responder melhor à pergunta científica.

> **EXECUTAR NO COLAB — 10.1.** Rode somente a(s) célula(s) indicada(s), aguarde a saída e observe a confirmação de que os arquivos de resultados foram gerados. Em seguida, volte a este ponto do README.

### Encerramento

A demonstração principal termina aqui. Os resultados ficam disponíveis para reprodução e para o artigo. Não é necessário executar as etapas 11–12 durante a fala principal.

<a name="etapa-11"></a>

## 11 — Complemento — curvas de aprendizagem e número de árvores

Se houver tempo ou uma pergunta sobre comportamento durante treinamento, demonstre a AUROC em função da quantidade de amostras e do número de árvores. Essas curvas usam apenas o treino e a validação interna; não são épocas de redes neurais.

> **EXECUTAR NO COLAB — 11.1 e 11.2.** Rode somente a(s) célula(s) indicada(s), aguarde a saída e observe as curvas de treino e validação e a evolução da Random Forest. Em seguida, volte a este ponto do README.

### Após a execução — interpretar

Compare o comportamento das curvas e a eventual diferença entre treino e validação, sem afirmar que o gráfico comprova ausência de sobreajuste. O número de árvores da busca principal continua fixado em 180.

<a name="etapa-12"></a>

## 12 — Complemento — análise exploratória por país

O país não foi utilizado como preditor. A análise complementar compara a discriminação no teste de respondentes dos EUA e de outros países.

> **EXECUTAR NO COLAB — 12.1.** Rode somente a(s) célula(s) indicada(s), aguarde a saída e observe as contagens e a AUROC dos subgrupos. Em seguida, volte a este ponto do README.

### Após a execução — interpretar

A análise é exploratória: subgrupos pequenos e selecionados não permitem concluir equidade ou transportabilidade.

---

## Como executar

### Google Colab (apresentação)

1. Baixe o arquivo original `survey.csv` na [página do Kaggle](https://www.kaggle.com/datasets/osmi/mental-health-in-tech-survey).
2. Abra o [notebook no Colab](https://colab.research.google.com/github/danhvf/mental-health-ml-uff/blob/main/Projeto_Saude_Mental_ML.ipynb).
3. Conecte o ambiente Python (CPU é suficiente). Execute a etapa 00 e selecione o CSV quando solicitado.
4. Siga as etapas 01–10 alternando com o README; 11–12 são complementares. Os gráficos e métricas serão calculados novamente. As versões das bibliotecas são impressas no início; pequenas diferenças numéricas podem ocorrer em ambientes diferentes.

O CSV bruto permanece fora do GitHub, pois contém texto livre potencialmente sensível. Não exiba comentários ou respostas individuais. O notebook baixa apenas o módulo de modelagem de um commit fixo do próprio repositório.

### Execução local

```bash
python -m venv .venv
# Windows: .venv\Scripts\Activate.ps1
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
# Coloque survey.csv em data/survey.csv
jupyter notebook Projeto_Saude_Mental_ML.ipynb
```

Execute a partir da raiz do repositório. Para regenerar o artigo após executar todas as etapas, inclusive as curvas complementares:

```bash
python artigo/atualizar_resultados.py
```

### Arquivos e reprodutibilidade

- [Notebook executável](Projeto_Saude_Mental_ML.ipynb): demonstração prática.
- [Implementação](src/modeling.py) e [testes](tests/test_pipeline.py): pipeline e verificações unitárias.
- [Métricas completas](resultados/metricas_modelos.csv) e [resultados JSON](resultados/resultados.json): resultados do experimento publicado.
- [Figuras](artigo/figuras/): gráficos gerados pelo notebook.
- [Artigo LaTeX](artigo/main.tex) e [bibliografia](artigo/referencias.bib).

A apresentação reorganiza o notebook e o README sem modificar os algoritmos, a amostra, a grade de hiperparâmetros ou os resultados publicados do artigo.

## Referências

- Open Sourcing Mental Illness. *Mental Health in Tech Survey* (2014). https://www.kaggle.com/datasets/osmi/mental-health-in-tech-survey
- McGrath et al. (2023). *Disclosure of Mental Health Problems or Suicidality at Work: A Systematic Review*. https://doi.org/10.3390/ijerph20085548
- Collins et al. (2024). *TRIPOD+AI Statement*. https://doi.org/10.1136/bmj-2023-078378
- Pedregosa et al. (2011). *Scikit-learn: Machine Learning in Python*. https://jmlr.org/papers/v12/pedregosa11a.html
- Bibliografia completa em `artigo/referencias.bib`.
