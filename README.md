# Saúde mental no setor de tecnologia
### Classificação supervisionada da busca por tratamento de saúde mental

**Daniel Fontoura** · Instituto de Computação — UFF · Introdução ao Aprendizado de Máquina para Saúde (2026.2)

[![Abrir no Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/danhvf/mental-health-ml-uff/blob/main/Projeto_Saude_Mental_ML.ipynb)

[Artigo científico (PDF)](artigo/main.pdf) · [Código de modelagem](src/modeling.py) · [Resultados publicados](resultados/resultados.json) · [Dataset OSMI 2014](https://www.kaggle.com/datasets/osmi/mental-health-in-tech-survey)

## Roteiro da apresentação

| Etapa | Discussão no README | Demonstração no Colab |
|---|---|---|
| 1 | Motivação e evolução da pergunta | 00 — preparar ambiente e CSV |
| 2 | Dataset e qualidade dos dados | 01 — auditoria e EDA |
| 3 | Desenho experimental e pré-processamento | 02 — cenários, partição e pipeline |
| 4 | Modelos e protocolo de validação | 03 — treinamento e seleção |
| 5 | Métricas e desempenho | 04–05 — tabela, ROC e matrizes |
| 6 | Ablação e investigação do resultado | 06–07 — comparação e ausências |
| 7 | Interpretabilidade e incerteza | 08–09 — permutação e bootstrap |
| 8 | Conclusões e próximos passos | 10 — exportação |
| Complemento | Comportamento durante treinamento | 11–12 — curvas e subgrupos |

## 1. Motivação e pergunta de pesquisa

A saúde mental no setor de tecnologia envolve não apenas características individuais, mas também acesso a cuidados, benefícios oferecidos pelas empresas e percepções sobre a possibilidade de discutir dificuldades no trabalho.

A proposta inicial buscava responder:

> É possível prever a probabilidade de um profissional de tecnologia buscar tratamento para saúde mental a partir de características do seu ambiente de trabalho?

Durante a implementação, observamos que o dataset informa se a pessoa **já buscou tratamento**, sem estabelecer quando isso ocorreu em relação às características do trabalho. Podemos estimar a probabilidade de pertencer à classe autorrelatada, mas não validar uma previsão futura a partir deste recorte transversal.

Por isso, preservamos a motivação organizacional e refinamos o alcance da investigação.

**Pergunta principal:** em que medida características e percepções do ambiente de trabalho permitem distinguir retrospectivamente profissionais que declararam já ter buscado tratamento de saúde mental?

**Pergunta complementar:** quanto a inclusão de informações pessoais e familiares melhora essa discriminação, e quanto do ganho adicional está associado à variável `work_interfere`?

O propósito é acadêmico: investigar associações preditivas e discutir potenciais barreiras organizacionais ao cuidado. Não se pretende diagnosticar transtornos, estimar risco clínico futuro ou classificar funcionários para decisões de RH.

## 2. Dataset e análise exploratória

**OSMI Mental Health in Tech Survey (2014)** — pesquisa voluntária, de corte transversal, sobre experiências de saúde mental no setor de tecnologia. Cada linha representa uma resposta ao questionário.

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

**Demonstração — Colab 01:** observar distribuição do target, campos ausentes e auditoria da idade e gênero.

## 3. Desenho experimental e preparação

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

**Demonstração — Colab 02:** inspecionar o pipeline, as features e a separação estratificada.

## 4. Modelagem e validação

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

**Demonstração — Colab 03:** executar o treinamento, observar as AUROCs de validação e os hiperparâmetros selecionados antes de consultar o teste.

## 5. Avaliação e interpretação das métricas

| Métrica | O que responde |
|---|---|
| AUROC (principal) | O modelo tende a ordenar um positivo acima de um negativo? Considera diferentes limiares. |
| AUPRC (average precision) | Como se comporta a relação entre precisão e recall em diferentes limiares? Implementada como AP. |
| Acurácia | Qual a proporção total de classificações corretas? |
| Precisão | Entre os classificados Yes, quantos realmente declararam Yes? |
| Recall | Entre os que declararam Yes, quantos foram identificados? |
| F1 | Qual o equilíbrio harmônico entre precisão e recall? |

A AUROC não é acurácia nem mede calibração das probabilidades. A matriz de confusão detalha os acertos e erros em um limiar específico.

### Resultados publicados (teste)

| Cenário | Algoritmo selecionado | AUROC | Acurácia | Precisão | Recall | F1 |
|---|---|---:|---:|---:|---:|---:|
| A | Regressão Logística | **0,698** | 0,663 | 0,675 | 0,648 | 0,661 |
| B | Regressão Logística | **0,898** | 0,837 | 0,832 | 0,852 | 0,842 |

A regressão logística foi selecionada nos dois cenários, com vantagem marginal sobre a Random Forest na validação cruzada. No teste de A, a floresta obteve AUROC de 0,708; isso não justifica trocar a seleção retrospectivamente. Não demonstramos superioridade estatística de uma arquitetura.

No modelo A, 83 verdadeiros positivos e 84 verdadeiros negativos correspondem a 167 acertos em 252 registros (66,3%). Os 45 falsos negativos são respondentes que declararam Yes, mas foram classificados No; não são pacientes cujo transtorno deixou de ser detectado.

**Demonstração — Colab 04–05:** tabela dos seis modelos, baseline, ROC e matrizes. A referência de 0,50 na ROC indica discriminação aleatória.

## 6. Ablação e investigação de work_interfere

O desempenho moderado de A responde à pergunta organizacional. O grande aumento de AUROC em B motivou uma investigação adicional.

| Configuração | AUROC | F1 |
|---|---:|---:|
| A — 18 organizacionais | 0,698 | 0,661 |
| B sem work_interfere — 21 atributos | 0,758 | 0,710 |
| B completo — 22 atributos | 0,898 | 0,842 |

O ganho descritivo é de cerca de 0,060 ao adicionar idade, gênero e histórico familiar, e de 0,139 ao adicionar a variável condicional. Os modelos são reajustados sem a variável na ablação, portanto essas diferenças não constituem decomposição causal.

**O que é work_interfere?** A pergunta indaga se uma condição de saúde mental, caso exista, interfere no trabalho. Não pergunta se o trabalho causa o transtorno ou a busca por tratamento.

Dos 264 registros sem resposta:

- 260 declararam No em treatment (98,5%).
- 4 declararam Yes (1,5%).

O padrão de ausência é informativo. A codificação permite ao algoritmo explorar esse sinal, que pode funcionar como atalho associativo. Não sabemos por que cada indivíduo deixou a pergunta em branco.

A AUROC de B não é fictícia, mas responde a uma tarefa ampliada e não deve ser interpretada como desempenho das variáveis organizacionais isoladamente.

**Demonstração — Colab 06–07:** gráfico de AUROC nos três cenários e tabela cruzada de work_interfere com treatment.

## 7. Interpretabilidade e incerteza

### Importância por permutação

Embaralhamos uma coluna de cada vez no teste e medimos a queda média da AUROC (12 repetições). Quanto maior a queda, mais o modelo depende daquela informação neste conjunto.

No cenário A, destacam-se `care_options` (0,0692) e `benefits` (0,0308). Em B, `work_interfere` domina com queda média de 0,2550. Esses valores não são percentuais de risco nem estimativas causais.

**Demonstração — Colab 08:** comparar os gráficos de importância em A e B.

### Incerteza

| Estimativa | IC95% bootstrap exploratório |
|---|---|
| AUROC A = 0,698 | [0,629; 0,763] |
| AUROC B = 0,898 | [0,858; 0,933] |
| Diferença B − A = 0,200 | [0,134; 0,263] |

Reamostramos os registros do teste com reposição 1.000 vezes. A diferença usa os mesmos índices para os dois modelos (bootstrap pareado). Os intervalos são condicionais aos modelos treinados e ao único teste, sem capturar toda a incerteza da seleção e treinamento.

**Demonstração — Colab 09:** calcular os intervalos. Colab 11, complementar: curvas de aprendizado e número de árvores, sem confundir com épocas de treinamento.

## 8. Conclusões e próximos passos

**Resposta à pergunta principal:** na amostra OSMI 2014, características e percepções do trabalho têm capacidade discriminativa moderada para classificar retrospectivamente o histórico de busca por tratamento (AUROC 0,698).

**Resposta complementar:** informações pessoais e familiares acrescentaram sinal (0,758 sem work_interfere). O desempenho de 0,898 no cenário completo depende fortemente da pergunta condicional e do seu padrão de ausência.

**Limites:** amostragem voluntária e não representativa, autorrelato, dados transversais de 2014, possível causalidade reversa, ausência de identificador para verificar respostas duplicadas e falta de validação externa. Parte das variáveis organizacionais mede percepções, não políticas auditadas. Não há evidência de causalidade, diagnóstico ou previsão futura validada. Não utilizar para decisões individuais de RH.

**Evolução da proposta inicial:** para estudar a busca futura por tratamento, seria necessário um desenho longitudinal: medir características e histórico inicial em t0, acompanhar novos episódios de busca por tratamento em t1 e validar o modelo em outras populações e períodos. Mesmo nesse desenho, causalidade exigiria investigação adicional.

A principal contribuição do trabalho é mostrar que melhorar métricas não equivale automaticamente a responder melhor à pergunta científica.

---

## Como executar

### Google Colab (apresentação)

1. Baixe o arquivo original `survey.csv` na [página do Kaggle](https://www.kaggle.com/datasets/osmi/mental-health-in-tech-survey).
2. Abra o [notebook no Colab](https://colab.research.google.com/github/danhvf/mental-health-ml-uff/blob/main/Projeto_Saude_Mental_ML.ipynb).
3. Conecte o ambiente Python (CPU é suficiente). Execute a etapa 00 e selecione o CSV quando solicitado.
4. Execute as etapas 01–10 em ordem; 11–12 são complementares. Os gráficos e métricas serão calculados novamente. As versões das bibliotecas são impressas no início; pequenas diferenças numéricas podem ocorrer em ambientes diferentes.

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
