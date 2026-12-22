# Ames Housing — Pipeline de Dados, SQL e Machine Learning

Projeto de análise e predição de preços de imóveis utilizando o **Ames Housing Dataset**, simulando uma solução ponta a ponta de apoio à precificação e análise de portfólio imobiliário. A arquitetura reúne ingestão de dados, modelagem relacional em PostgreSQL, consultas analíticas, treinamento e avaliação de modelos de regressão e uma aplicação interativa em Streamlit.

O objetivo é investigar a relação entre as características dos imóveis e seus preços de venda e disponibilizar os resultados por meio de um pipeline reproduzível e de um dashboard. Os valores monetários seguem a unidade original do conjunto de dados e são apresentados em dólares americanos (US$).

## Demonstração da aplicação

O dashboard foi desenvolvido com Streamlit e disponibiliza funcionalidades de análise do mercado imobiliário, estimativa de preços e avaliação dos modelos de Machine Learning.

### Visão geral do mercado

![Visão geral do mercado](imgs/dashboard/visao-geral.png)

### Estimativa de preço

![Formulário de estimativa](imgs/dashboard/estimativa-formulario.png)

![Resultado da estimativa](imgs/dashboard/estimativa-resultado.png)

### Desempenho e interpretabilidade

![Desempenho dos modelos](imgs/dashboard/desempenho-modelo.png)

![Importância das variáveis](imgs/dashboard/importancia-variaveis.png)

## Visualizações da análise experimental

Além do dashboard, o projeto inclui visualizações produzidas durante a avaliação experimental dos modelos.

### Valores reais versus previstos

![Valores reais versus previstos](imgs/valores-reais-previstos.png)

### Comparação dos modelos por validação cruzada

![Comparação dos modelos por validação cruzada](imgs/comparacao-modelos-k-fold.png)

### Importância das características por permutação

![Importância das características por permutação](imgs/importancia-permutacao.png)

## Funcionalidades

- Download do dataset com KaggleHub e carga em tabelas relacionais no PostgreSQL.
- Limpeza de dados, tratamento de ausências semânticas e engenharia de atributos.
- Pré-processamento numérico e categórico integrado a um `Pipeline` do Scikit-learn.
- Comparação de Dummy Regressor, Random Forest, Gradient Boosting e K-Nearest Neighbors.
- Otimização de hiperparâmetros com Optuna e validação cruzada.
- Persistência do pipeline treinado, métricas, metadados e resultados experimentais.
- Consultas analíticas PostgreSQL com Views, índices, CTEs, subconsultas e funções de janela.
- Inferência independente do treinamento por meio de `AmesHousingPredictor`.
- Dashboard Streamlit para exploração do mercado, estimativa de preços e avaliação do modelo.
- Testes automatizados para preparação dos dados, contrato de inferência e integração com PostgreSQL.

## Tecnologias utilizadas

| Categoria | Tecnologias |
|---|---|
| Linguagem | Python |
| Manipulação de dados | Pandas, NumPy |
| Visualização | Matplotlib, Plotly |
| Machine Learning | Scikit-learn |
| Otimização de hiperparâmetros | Optuna |
| Ingestão de dados | KaggleHub |
| Banco de dados | PostgreSQL |
| Acesso ao banco | SQLAlchemy, Psycopg |
| Aplicação web | Streamlit |
| Business Intelligence | Power BI (PBIP, TMDL, PBIR, DAX, Power Query M) |
| Persistência do modelo | Joblib |
| Testes | Pytest, pytest-cov |
| Desenvolvimento exploratório | Jupyter Notebook / Google Colab |

## Dataset

O projeto utiliza o **Ames Housing Dataset**, disponibilizado no Kaggle, com características residenciais e informações sobre as vendas de imóveis.

- **Fonte configurada:** `shashanknecrothapa/ames-housing-dataset`
- **Variável-alvo:** `SalePrice`
- **Registros utilizados na execução validada:** 2.930
- **Features utilizadas pelo modelo:** 81

A divisão experimental registrada em `metadata.json` utiliza 80% dos registros para treinamento e 20% para teste:

| Conjunto | Registros | Proporção |
|---|---:|---:|
| Treinamento | 2.344 | 80% |
| Teste (holdout) | 586 | 20% |
| **Total** | **2.930** | **100%** |

Os identificadores `Order` e `PID` são removidos da matriz de atributos. A variável `SalePrice` é utilizada como alvo e não integra as features de entrada.

## Arquitetura da solução

A solução é organizada em camadas com responsabilidades distintas:

```text
                  KaggleHub / CSV
                    /       \
                   v         v
             src/etl.py   src/data_processing.py
                 |                 |
                 v                 v
             PostgreSQL       src/train.py
                 |                 |
                 |                 +----> artifacts/model_pipeline.joblib
                 |                 +----> artifacts/metrics.json
                 |                 +----> artifacts/metadata.json
                 |                 +----> artifacts/*.csv
                 |                              |
                 |                              v
                 |                        src/predict.py
                 |                              |
                 +------------------------------+
                                |
                                v
                       app/dashboard.py
                            Streamlit

PostgreSQL:
  bairros | localizacao | imoveis | qualidade_estrutura | vendas
  Views analíticas para exploração do mercado
```

**Separação importante:** o ETL popula a camada relacional PostgreSQL para consultas e análises do dashboard. O treinamento do modelo obtém o dataset e aplica as transformações definidas nos módulos de Machine Learning; não se deve interpretar isso como treinamento diretamente sobre as Views PostgreSQL.

## Pipeline de dados e preparação

O dataset pode ser baixado pelo KaggleHub ou informado por meio de um caminho CSV local. A preparação dos dados inclui:

- Verificação da estrutura e dos tipos de dados.
- Conversão e validação da variável-alvo `SalePrice`, removendo alvos ausentes ou não positivos.
- Exclusão dos identificadores `Order` e `PID` da matriz de features.
- Tratamento das ausências semanticamente associadas à inexistência de uma característica, como `Alley`, `Pool QC`, `Fence`, `Fireplace Qu`, `Misc Feature` e `Mas Vnr Type`, utilizando a categoria `None`.
- Criação de `Idade_da_Casa`, calculada por `Yr Sold - Year Built`.
- Criação de `Anos_desde_Reforma`, calculada por `Yr Sold - Year Remod/Add`.

### Pré-processamento

O pré-processamento é implementado com `Pipeline` e `ColumnTransformer` do Scikit-learn.

**Atributos numéricos:**

- Imputação de valores ausentes pela mediana.
- Padronização com `StandardScaler`.

**Atributos categóricos:**

- Imputação de valores ausentes pela categoria mais frequente.
- Codificação com `OneHotEncoder(handle_unknown="ignore")`.

As transformações ficam dentro do pipeline e são ajustadas nos dados de treinamento de cada fold. Essa organização evita que estatísticas calculadas em dados de validação ou teste sejam utilizadas indevidamente durante o ajuste do pré-processamento.

## Banco de dados e análises SQL

A camada relacional utiliza PostgreSQL e organiza os dados em cinco tabelas:

| Tabela | Responsabilidade |
|---|---|
| `bairros` | Cadastro dos bairros. |
| `localizacao` | Zoneamento, características da rua e atributos do lote. |
| `imoveis` | Identificação e características gerais dos imóveis. |
| `qualidade_estrutura` | Qualidade, condição, áreas, cômodos, porão, garagem e demais características estruturais. |
| `vendas` | Mês, ano, tipo, condição e preço de venda. |

Os relacionamentos são definidos por chaves estrangeiras:

- `localizacao.bairro_id` → `bairros.bairro_id`.
- `imoveis.localizacao_id` → `localizacao.localizacao_id`.
- `qualidade_estrutura.imovel_id` → `imoveis.imovel_id`.
- `vendas.imovel_id` → `imoveis.imovel_id`.

Na carga validada, `bairros` contém 28 registros; `localizacao`, `imoveis`, `qualidade_estrutura` e `vendas` contêm 2.930 registros cada. As verificações executadas não encontraram registros órfãos nas quatro relações. A unicidade observada nos dados carregados foi de 2.930 valores distintos nas relações 1:1 verificadas.

### Views analíticas

O arquivo `sql/analytics.sql` cria Views que concentram consultas reutilizáveis pelo dashboard e por análises exploratórias:

| View | Finalidade |
|---|---|
| `vw_imoveis_dashboard` | Consolida localização, imóvel, qualidade/estrutura e venda. |
| `vw_kpis_gerais` | Apresenta indicadores gerais de vendas e imóveis reformados. |
| `vw_preco_por_qualidade` | Resume preços por nível de qualidade geral. |
| `vw_valorizacao_reforma` | Compara descritivamente preços por ano e condição de reforma. |
| `vw_ranking_bairros` | Ordena bairros por preço médio e preço por sq ft. |
| `vw_evolucao_vendas` | Resume vendas por ano/mês, com `LAG` e média móvel. |
| `vw_imoveis_acima_media_bairro` | Identifica imóveis com preço acima da média do próprio bairro. |

As consultas também demonstram `JOIN`, CTE, subconsultas, agregações, `DENSE_RANK`, `ROW_NUMBER`, `LAG`, índices e `EXPLAIN (ANALYZE, BUFFERS)`.

**Cuidados de interpretação:** `vw_valorizacao_reforma` apresenta uma comparação descritiva e não demonstra que a reforma causou valorização. A média móvel de `vw_evolucao_vendas` considera as três observações mensais disponíveis; quando existem meses sem vendas, essas observações não correspondem necessariamente a três meses consecutivos do calendário.

## Metodologia de Machine Learning

### Modelos avaliados

Foram comparados os seguintes algoritmos de regressão:

| Modelo | Papel no experimento |
|---|---|
| Dummy Regressor | Baseline baseado na mediana dos preços de treinamento. |
| Random Forest Regressor | Ensemble de árvores de decisão. |
| Gradient Boosting Regressor | Ensemble construído sequencialmente. |
| KNeighbors Regressor (KNN) | Regressão baseada na proximidade entre amostras. |

### Otimização e validação

A otimização utiliza Optuna com o sampler TPE (*Tree-structured Parzen Estimator*). São conduzidos estudos independentes para Random Forest, Gradient Boosting e KNN, com 50 tentativas por modelo. O critério de otimização é o RMSE médio na validação cruzada de 5 folds.

A execução validada utiliza `random_state=42`, `test_size=0.20` e cinco folds. O conjunto holdout de 586 registros é reservado para a avaliação final após a seleção dos hiperparâmetros.

### Métricas

- **RMSE (Root Mean Squared Error):** raiz do erro quadrático médio; penaliza mais fortemente erros absolutos elevados.
- **MAE (Mean Absolute Error):** média dos valores absolutos dos erros de previsão.
- **R² (Coeficiente de Determinação):** indica a proporção da variabilidade do alvo explicada pelo modelo em relação à referência da média no conjunto avaliado.

O RMSE é a métrica principal de seleção durante a validação cruzada. O modelo final é ajustado com o conjunto de treinamento e avaliado no holdout.

### Interpretabilidade e análise de outliers

A importância por permutação (*Permutation Importance*) avalia quanto o desempenho do modelo muda quando os valores de uma feature são embaralhados. É uma medida de importância preditiva, não de causalidade nem de contribuição percentual direta ao preço. A interpretação também pode ser afetada por correlações entre atributos.

O projeto investiga registros com `Gr Liv Area` superior a 4.000 pés quadrados. A análise é de sensibilidade e não aplica remoção automática desses registros no experimento principal (`automatic_filter_applied=false`, conforme os metadados da execução validada).

## Resultados do experimento

Na execução registrada em `artifacts/metadata.json`, o modelo selecionado foi **Gradient Boosting (otimizado)**.

### Comparação dos modelos otimizados

Resultados de RMSE médio na validação cruzada:

| Modelo | RMSE CV |
|---|---:|
| Random Forest otimizado | 25.565,39 |
| **Gradient Boosting otimizado** | **23.847,31** |
| KNN otimizado | 31.000,63 |

### Avaliação no conjunto de teste

| Métrica | Gradient Boosting otimizado | Dummy Regressor (baseline) |
|---|---:|---:|
| RMSE | **23.847,96** | 94.322,62 |
| MAE | **13.944,59** | 63.838,10 |
| R² | **0,9291** | -0,1097 |

Em relação ao baseline, o modelo selecionado reduziu o RMSE em aproximadamente **74,7%** e o MAE em aproximadamente **78,2%**. O R² foi de -0,1097 no baseline para 0,9291 no Gradient Boosting, uma diferença de 1,0387 ponto na escala da métrica.

O R² de 0,9291 indica que o modelo explica aproximadamente 92,91% da variabilidade do `SalePrice` no holdout utilizado. Não representa 92,91% de acurácia nem garante o mesmo desempenho em novos conjuntos de dados.

### Faixa empírica de erro

O dashboard também apresenta uma faixa em torno da previsão, construída com o percentil 90 dos erros absolutos do holdout. Na execução registrada, o raio foi de **US$ 26.535,84**.

Essa faixa é uma referência empírica observada no holdout. Não é intervalo de confiança estatístico, intervalo de predição formalmente calibrado nem garantia de que o erro de uma previsão individual ficará dentro desses limites.

## Dashboard Streamlit

A aplicação é executada em `app/dashboard.py` e possui três páginas:

### 1. Visão geral do mercado

Consulta as Views PostgreSQL para apresentar indicadores de vendas e características dos imóveis, incluindo quantidade de vendas, preço médio e mediano, preço médio por sq ft, qualidade média, quantidade e percentual de imóveis reformados, ranking de bairros, preço por qualidade e evolução das vendas.

Na execução validada pela interface, foram apresentados 2.930 registros de venda, preço médio de US$ 180.796, preço mediano de US$ 160.000, preço médio de US$ 121,30 por sq ft e qualidade média de 6,09.

### 2. Estimativa de preço

Recebe características do imóvel e reutiliza `AmesHousingPredictor`, definido em `src/predict.py`, para carregar o pipeline salvo e produzir a estimativa. O formulário utiliza os valores padrão registrados nos metadados para atributos não preenchidos e recalcula as duas features derivadas a partir dos anos informados.

A faixa empírica é exibida junto à estimativa, acompanhada da ressalva sobre sua interpretação. O dashboard não executa treinamento durante a previsão.

### 3. Desempenho do modelo

Apresenta as métricas do holdout e do baseline, resultados de validação cruzada, comparação dos modelos, importância por permutação, previsões de teste, análise de outliers e metadados do experimento. As informações são lidas dos arquivos JSON e CSV gerados pelo treinamento.

## Artefatos gerados

O treinamento salva os resultados em `artifacts/`:

```text
artifacts/
├── model_pipeline.joblib
├── metrics.json
├── metadata.json
├── cross_validation_results.csv
├── permutation_importance.csv
├── test_predictions.csv
└── outlier_sensitivity.csv
```

| Arquivo | Conteúdo |
|---|---|
| `model_pipeline.joblib` | Pipeline completo: pré-processamento e estimador Gradient Boosting selecionado. |
| `metrics.json` | Métricas do modelo e baseline, além do raio empírico de erro. |
| `metadata.json` | Target, nomes e tipos das features, defaults, parâmetros e configuração do experimento. |
| `cross_validation_results.csv` | Resultados de comparação por validação cruzada. |
| `permutation_importance.csv` | Resultados da importância por permutação. |
| `test_predictions.csv` | Valores reais e previstos no holdout. |
| `outlier_sensitivity.csv` | Resultados da análise de sensibilidade a outliers. |

Esses artefatos permitem realizar inferências e consultar os resultados sem executar novamente as tentativas de otimização do Optuna. O projeto mantém os artefatos oficiais necessários à aplicação; dados brutos, credenciais e arquivos temporários não devem ser versionados.

## Estrutura do projeto

A arquitetura separa ingestão, banco de dados, processamento, treinamento, inferência desacoplada e interface web:

```text
ames_housing/
├── .github/workflows/       # Pipeline de CI com Pytest (tests.yml)
├── app/                     # Aplicação interativa em Streamlit (dashboard.py)
├── artifacts/               # Modelo serializado (.joblib), métricas e metadados do experimento
├── data/                    # Dados locais (raw/ e processed/ — não versionados)
├── docs/                    # Documentação aprofundada (ARCHITECTURE.md, POWERBI.md, TESTING.md)
├── imgs/                    # Gráficos experimentais e capturas do dashboard
├── notebooks/               # Análise exploratória original (.ipynb e .py)
├── powerbi/                 # Projeto Power BI (.pbip: TMDL, PBIR, DAX e Power Query M)
├── sql/                     # Modelagem relacional (schema.sql) e Views analíticas (analytics.sql, powerbi.sql)
├── src/                     # Módulos principais (config, data_processing, etl, evaluation, export_powerbi, predict, train)
├── tests/                   # Testes unitários e de integração com PostgreSQL
├── .env.example             # Modelo de variáveis de ambiente
├── pytest.ini               # Configuração da suíte de testes
└── requirements.txt         # Dependências do projeto
```

> Detalhes sobre a responsabilidade de cada módulo estão documentados em [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

## Instalação e configuração

### 1. Ambiente virtual e dependências

Na raiz do repositório, crie o ambiente virtual e instale os pacotes necessários:

```powershell
# Windows (PowerShell)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# Linux / macOS
# python3 -m venv .venv && source .venv/bin/activate

python -m pip install -r requirements.txt
```

### 2. Banco de dados PostgreSQL

O PostgreSQL é necessário para executar o ETL, as consultas analíticas e a aba de visão geral do dashboard (a inferência isolada via `AmesHousingPredictor` funciona sem o banco).

1. Certifique-se de ter um servidor PostgreSQL ativo.
2. Crie um banco de dados chamado `ames_housing` (via pgAdmin ou terminal):

```sql
CREATE DATABASE ames_housing OWNER postgres;
```

### 3. Variáveis de ambiente

Copie o arquivo de exemplo e configure suas credenciais locais (não versione o `.env`):

```powershell
Copy-Item .env.example .env
```

Edite o `.env` ajustando a string de conexão do PostgreSQL:

```dotenv
DATABASE_URL=postgresql+psycopg://USUARIO:SENHA@localhost:5432/ames_housing
AMES_TEST_DATABASE_URL=postgresql+psycopg://USUARIO:SENHA@localhost:5432/ames_housing

# Configurações do experimento
DATASET_HANDLE=shashanknecrothapa/ames-housing-dataset
AMES_TARGET=SalePrice
RANDOM_STATE=42
TEST_SIZE=0.20
N_SPLITS=5
N_TRIALS=50
CV_N_JOBS=1
RUN_OUTLIER_SENSITIVITY=true
GR_LIV_AREA_THRESHOLD=4000
N_REPEATS_IMPORTANCE=10
TOP_FEATURES=15
```

> **Nota sobre testes:** Como os testes de integração atuais realizam apenas consultas de leitura, `AMES_TEST_DATABASE_URL` pode apontar para o mesmo banco da aplicação (`ames_housing`). Caso a variável seja omitida, a suíte ignora automaticamente os testes de banco.

## Como executar

### 1. Preparar o schema PostgreSQL

Crie ou selecione o banco `ames_housing` e execute o conteúdo de `sql/schema.sql` no banco correto. Isso cria as tabelas e restrições definidas pelo projeto.

O arquivo pode ser aberto e executado pelo Query Tool do pgAdmin conectado ao banco `ames_housing`. Também é possível utilizar `psql` se o cliente estiver instalado e disponível no PATH.

### 2. Executar o ETL

Para obter o dataset pelo KaggleHub e realizar a carga conforme a configuração do projeto:

```powershell
python -m src.etl
```

Para indicar um CSV já disponível localmente:

```powershell
python -m src.etl --csv data/raw/AmesHousing.csv
```

### 3. Criar índices e Views analíticas

Após a carga dos dados, execute `sql/analytics.sql` no banco `ames_housing`. O script cria os índices, atualiza estatísticas com `ANALYZE` e define as Views utilizadas nas consultas e no dashboard.

### 4. Treinar o modelo

Execução rápida, sem tentativas de otimização Optuna:

```powershell
python -m src.train --n-trials 0
```

Treinamento completo, utilizando `N_TRIALS` tentativas para cada um dos três modelos otimizados:

```powershell
python -m src.train
```

O treinamento gera ou atualiza os arquivos em `artifacts/`. Para reproduzir as previsões publicadas no dashboard, utilize os artefatos correspondentes à mesma execução dos resultados apresentados no README.

### 5. Executar o dashboard

Com o PostgreSQL populado, as Views criadas e os artefatos do modelo disponíveis:

```powershell
streamlit run app/dashboard.py
```

O Streamlit exibirá no terminal o endereço local da aplicação.

### 6. Preparar e abrir o Power BI (opcional)

O projeto mantém o Streamlit como aplicação principal e oferece um projeto Power BI complementar em `powerbi/AmesHousing.pbip` (3 páginas: Visão Geral do Mercado, Bairros e Características, Desempenho do Modelo ML):

```powershell
# Opcional: criar as views estrela no PostgreSQL (sql/powerbi.sql)
# Exportar CSVs de mercado + ML para data/powerbi/
python -m src.export_powerbi

# Ou apenas os artefatos de ML (sem PostgreSQL nem CSV bruto)
python -m src.export_powerbi --ml-only
```

Depois abra `powerbi/AmesHousing.pbip` no Power BI Desktop e clique em **Atualizar**. Consulte [`docs/POWERBI.md`](docs/POWERBI.md) para alternar entre modo CSV e PostgreSQL direto e conferir o catálogo de medidas DAX.

## Testes automatizados

A suíte utiliza Pytest e cobre as regras de preparação de dados, a construção do pipeline, a validação do contrato de entrada, a inferência e a integração com PostgreSQL.

Execute todos os testes habilitados:

```powershell
python -m pytest -v
```

Execute somente os testes unitários:

```powershell
python -m pytest -m "not integration" -v
```

Execute somente os testes de integração com PostgreSQL (requer `AMES_TEST_DATABASE_URL` configurada no `.env` ou na sessão):

```powershell
python -m pytest -m integration -v
```

A última execução completa reportada durante o desenvolvimento foi de **31 testes aprovados em 11,64 segundos**. Esse resultado descreve aquela execução local e não constitui garantia de que os testes passarão em qualquer ambiente ou versão de dependências.

Mais detalhes sobre a arquitetura e a estratégia de testes estão em [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) e [`docs/TESTING.md`](docs/TESTING.md).

## Limitações e interpretação

- O desempenho apresentado corresponde a uma divisão específica de treinamento e teste, com semente fixa. Outras divisões, versões de dependências ou alterações nos dados podem produzir resultados diferentes.
- A validação cruzada estima o desempenho em folds do conjunto de treinamento; não substitui a avaliação em dados externos.
- A importância por permutação pode ser influenciada por correlações entre features e não demonstra causalidade.
- A análise de outliers utiliza o limiar configurado para `Gr Liv Area`; não demonstra que todos os valores extremos sejam inofensivos.
- A comparação por ano/condição de reforma é descritiva e não mede o efeito causal de uma reforma sobre o preço.
- A faixa empírica de erro é calculada a partir do holdout e não é um intervalo de confiança nem uma garantia individual.
- O modelo foi desenvolvido para fins educacionais e experimentais. Não constitui avaliação imobiliária profissional, recomendação de investimento ou cotação de mercado em tempo real.
- O dashboard depende de PostgreSQL, das Views analíticas e dos artefatos do treinamento. A página de desempenho também depende dos arquivos de avaliação presentes em `artifacts/`.

## Aprendizados

O desenvolvimento deste projeto proporcionou experiência prática com:

- Análise exploratória e preparação de dados tabulares.
- Tratamento de valores ausentes e engenharia de atributos.
- Construção de pipelines de pré-processamento e prevenção de data leakage.
- Comparação de algoritmos de regressão e otimização de hiperparâmetros.
- Validação cruzada, avaliação em holdout e interpretabilidade.
- Ingestão de dados e modelagem relacional em PostgreSQL.
- Consultas analíticas com SQL, Views, CTEs e funções de janela.
- Organização de código em módulos e separação entre treinamento e inferência.
- Persistência e reutilização de modelos treinados.
- Desenvolvimento de aplicações interativas com Streamlit.
- Testes automatizados e integração contínua.

## Autoria

**Projeto desenvolvido por Ruan Andrew.**

Estudante de Análise e Desenvolvimento de Sistemas no Instituto Federal de Educação, Ciência e Tecnologia de Pernambuco (IFPE).

[GitHub](https://github.com/RuanAndrew) · [Portfólio](https://ruanandrew.github.io) · [LinkedIn](https://linkedin.com/in/ruan-andrew/)