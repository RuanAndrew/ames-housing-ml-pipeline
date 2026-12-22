# Arquitetura do Ames Housing

## Visão em camadas

### 1. Ingestão e persistência analítica

`src/etl.py` obtém o CSV (por KaggleHub ou caminho local) e popula o PostgreSQL. A estrutura relacional é definida em `sql/schema.sql`; `sql/analytics.sql` cria índices, atualiza estatísticas e define Views para exploração.

O esquema divide os dados em dimensões e fatos relacionados:

- `bairros` e `localizacao` descrevem contexto geográfico;
- `imoveis` guarda identificação e características gerais;
- `qualidade_estrutura` guarda detalhes construtivos;
- `vendas` guarda o evento e o preço de venda.

O ETL e a camada SQL têm objetivos analíticos e de persistência. O treinamento descrito a seguir lê o dataset conforme o contrato implementado em `src.train`; não se deve presumir que o treinamento consulta as Views do PostgreSQL se o código não fizer essa integração explicitamente.

### 2. Preparação e treinamento

`src/data_processing.py` reúne as regras de limpeza, engenharia de atributos, separação de X/y e construção do pré-processador. O pipeline contém:

- atributos numéricos: imputação pela mediana e padronização;
- atributos categóricos: imputação pela moda e One-Hot Encoding com tolerância a categorias desconhecidas;
- estimador final de regressão.

`src/train.py` compara modelos de referência e modelos otimizados. A validação cruzada usa a métrica RMSE; a otimização de hiperparâmetros é conduzida pelo Optuna. O conjunto holdout é utilizado para avaliação final.

### 3. Artefatos e inferência

O treinamento grava artefatos em `artifacts/`:

| Artefato | Consumidor/finalidade |
|---|---|
| `model_pipeline.joblib` | Pipeline completo de pré-processamento + estimador. |
| `metadata.json` | Contrato de features, defaults, configuração e hiperparâmetros. |
| `metrics.json` | Métricas, baseline e raio empírico da faixa de erro. |
| `cross_validation_results.csv` | Comparação por validação cruzada. |
| `permutation_importance.csv` | Importância por permutação. |
| `test_predictions.csv` | Valores reais e estimados no holdout. |
| `outlier_sensitivity.csv` | Análise de sensibilidade configurada para área habitável. |

`src/predict.py` oferece `AmesHousingPredictor`, que carrega os artefatos, valida o formato de entrada e reutiliza o pipeline salvo. O método `predict_with_error_band` devolve a estimativa e a faixa empírica documentada em `metrics.json`.

### 4. Apresentação

`app/dashboard.py` implementa três páginas Streamlit:

- **Visão geral:** consulta Views PostgreSQL e apresenta indicadores e gráficos de mercado.
- **Estimativa de preço:** coleta características, combina entradas com defaults de treino, recalcula features derivadas e chama `AmesHousingPredictor`.
- **Desempenho:** lê JSON/CSV de `artifacts/` para mostrar métricas, comparação de modelos, explicabilidade, previsões e análise de outliers.

O dashboard não deve conter lógica de treinamento duplicada. A inferência permanece em `src/predict.py`; o acesso ao banco é feito com SQLAlchemy e as consultas são definidas no código da aplicação.

### 5. Camada complementar de Power BI

O projeto também inclui uma integração complementar em Power BI (`.pbip` com TMDL e PBIR):

- `sql/powerbi.sql`: views estrela somente leitura (`vw_pbi_dim_bairros`, `vw_pbi_dim_localizacao`, `vw_pbi_dim_calendario`, `vw_pbi_fato_vendas`);
- `src/export_powerbi.py`: exporta tabelas de mercado (via PostgreSQL ou CSV bruto) e tabelas derivadas de `artifacts/` para `data/powerbi/`;
- `powerbi/AmesHousing.pbip`: modelo semântico TMDL (com parâmetro `DataSourceMode` para alternar entre CSV e PostgreSQL) e relatório PBIR com 3 páginas (`visao_geral`, `bairros_caracteristicas`, `desempenho_ml`).

Detalhes de configuração e dicionário de medidas DAX estão em [`docs/POWERBI.md`](POWERBI.md).

## Contratos importantes

### Contrato de features

O `metadata.json` registra a ordem e os nomes esperados pelo modelo. Na execução validada foram registradas 81 features, com `SalePrice` como target e `Order`/`PID` fora da matriz de entrada. A inferência deve enviar todas as features esperadas e manter os nomes originais do dataset.

### Features derivadas

- `Idade_da_Casa = Yr Sold - Year Built`
- `Anos_desde_Reforma = Yr Sold - Year Remod/Add`

Essas transformações precisam permanecer consistentes entre treinamento e inferência.

### Persistência de Views

O dashboard depende das Views `vw_kpis_gerais`, `vw_ranking_bairros`, `vw_evolucao_vendas` e `vw_preco_por_qualidade`. A página de desempenho lê os CSVs de avaliação e JSONs gravados em `artifacts/`.
