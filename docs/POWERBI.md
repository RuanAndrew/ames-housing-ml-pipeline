# Integração com Power BI

O projeto adiciona uma camada complementar de Business Intelligence em **Power BI** (formato de projeto aberto **`.pbip`** com modelo semântico **TMDL** e relatório **PBIR**), mantendo o dashboard Streamlit existente inalterado.

## Visão geral da arquitetura

```text
PostgreSQL (tabelas relacionais)            Artefatos de ML (artifacts/)
          |                                           |
          v                                           |
    sql/powerbi.sql (Views Star Schema)               |
    - vw_pbi_dim_bairros                              |
    - vw_pbi_dim_localizacao                          |
    - vw_pbi_dim_calendario                           |
    - vw_pbi_fato_vendas                              |
          |                                           |
          +---------------+---------------------------+
                          |
                          v
          src/export_powerbi.py (CSVs em data/powerbi/)
          (ou conexão direta PostgreSQL para mercado)
                          |
                          v
            powerbi/AmesHousing.pbip
            ├── AmesHousing.SemanticModel (TMDL + DAX + parâmetros M)
            └── AmesHousing.Report        (PBIR com 3 páginas + tema)
```

As views `vw_pbi_*` são exclusivamente de leitura e não alteram o schema relacional nem o treinamento dos modelos de Machine Learning.

## Estrutura dos arquivos

```text
powerbi/
├── AmesHousing.pbip
├── AmesHousing.SemanticModel/
│   ├── definition.pbism
│   └── definition/
│       ├── database.tmdl
│       ├── model.tmdl
│       ├── expressions.tmdl       # Parâmetros DataSourceMode, CsvFolderPath, PgServer, PgDatabase
│       ├── relationships.tmdl     # Modelo estrela (1:* e 1:1)
│       ├── cultures/pt-BR.tmdl
│       └── tables/                # 4 tabelas de mercado, 5 de ML e _Medidas
├── AmesHousing.Report/
│   ├── definition.pbir
│   ├── StaticResources/RegisteredResources/AmesHousingTheme.json
│   └── definition/
│       ├── version.json
│       ├── report.json
│       └── pages/                 # visao_geral, bairros_caracteristicas, desempenho_ml
├── dax/medidas.dax                # Catálogo legível das medidas DAX
└── power_query/                   # Consultas M de referência (CSV e PostgreSQL)
```

## Passo 1 — Gerar ou preparar os dados

### Opção A — Modo CSV (offline, padrão do `.pbip`)

Gera todos os 9 arquivos CSV em `data/powerbi/` (as 4 tabelas de mercado e as 5 tabelas de ML):

```powershell
# Tenta PostgreSQL primeiro; se indisponível, usa CSV único em data/raw/
python -m src.export_powerbi

# Explicitamente a partir do PostgreSQL (requer sql/powerbi.sql executado)
python -m src.export_powerbi --source postgres

# Explicitamente a partir de um CSV bruto local do Ames Housing
python -m src.export_powerbi --source csv --csv data/raw/AmesHousing.csv

# Apenas tabelas de Machine Learning (a partir de artifacts/, sem banco nem CSV bruto)
python -m src.export_powerbi --ml-only
```

### Opção B — Modo PostgreSQL direto (tabelas de mercado)

1. Certifique-se de ter executado `sql/schema.sql`, o ETL (`python -m src.etl`) e `sql/analytics.sql`.
2. Execute `sql/powerbi.sql` no banco `ames_housing` (via pgAdmin ou `psql`) para criar as views `vw_pbi_*`.
3. Gere ao menos os CSVs de ML (que sempre são lidos de `artifacts/`):

```powershell
python -m src.export_powerbi --ml-only
```

4. Instale o driver **Npgsql** compatível com o Power BI Desktop (conector nativo PostgreSQL do Windows) caso ainda não esteja instalado.

## Passo 2 — Abrir no Power BI Desktop

1. Utilize uma versão atualizada do **Power BI Desktop** no Windows.
   - Em versões que ainda exibem os recursos como visualização, habilite em **Arquivo → Opções e configurações → Opções → Recursos de visualização**:
     - *Opções de salvamento de projetos do Power BI (.pbip)*
     - *Armazenar modelo semântico usando formato TMDL*
     - *Armazenar relatórios usando formato de relatório aprimorado (PBIR)*
2. Abra o arquivo `powerbi/AmesHousing.pbip`.
3. Ajuste os parâmetros em **Transformar dados → Editar parâmetros**, se necessário:
   - `DataSourceMode`: `"CSV"` (padrão) ou `"PostgreSQL"`.
   - `CsvFolderPath`: caminho absoluto da pasta `data/powerbi` na sua máquina (padrão: `C:\Projects\ML\ames_housing\data\powerbi`).
   - `PgServer`: endereço e porta do servidor PostgreSQL (padrão: `localhost:5432`).
   - `PgDatabase`: nome do banco (padrão: `ames_housing`).
4. Clique em **Atualizar** para carregar os dados no modelo em memória.

> **Nota sobre autenticação no modo PostgreSQL:** Na primeira atualização com `DataSourceMode = "PostgreSQL"`, o Power BI solicitará as credenciais de banco de dados (tipo *Database*), armazenadas apenas localmente na sua máquina.

## Modelo semântico (Star Schema)

### Tabelas de mercado

| Tabela | Grão | Origem PostgreSQL | Origem CSV |
|---|---|---|---|
| `dim_bairros` | 1 bairro | `vw_pbi_dim_bairros` | `dim_bairros.csv` |
| `dim_localizacao` | 1 imóvel | `vw_pbi_dim_localizacao` | `dim_localizacao.csv` |
| `dim_calendario` | 1 mês | `vw_pbi_dim_calendario` | `dim_calendario.csv` |
| `fato_vendas` | 1 venda/imóvel | `vw_pbi_fato_vendas` | `fato_vendas.csv` |

Relacionamentos ativos:
- `fato_vendas[bairro_id]` → `dim_bairros[bairro_id]` (`*:1`)
- `fato_vendas[data_referencia]` → `dim_calendario[data_referencia]` (`*:1`)
- `fato_vendas[imovel_id]` → `dim_localizacao[imovel_id]` (`1:1`, filtro bidirecional)

### Tabelas de Machine Learning

| Tabela | Origem em `artifacts/` | Conteúdo |
|---|---|---|
| `ml_metricas` | `metrics.json` + `metadata.json` | Métricas do modelo selecionado vs baseline, raio q90 e configuração do experimento |
| `ml_comparacao_cv` | `cross_validation_results.csv` | RMSE médio e desvio padrão por modelo na validação cruzada |
| `ml_importancia_permutacao` | `permutation_importance.csv` | Ranking e importância preditiva média por permutação |
| `ml_previsoes_teste` | `test_predictions.csv` | Valores reais, previstos, resíduos, erro % e limites empíricos q90 no holdout |
| `ml_sensibilidade_outliers` | `outlier_sensitivity.csv` | RMSE por fold com e sem filtro de `Gr Liv Area > 4.000` |

## Páginas do relatório

1. **Visão Geral do Mercado (`visao_geral`)**
   - Segmentadores: Ano da venda, Bairro e Imóvel reformado.
   - KPIs: Total de vendas, Preço médio, Preço mediano, Preço médio/sq ft, Qualidade média, % imóveis reformados, Volume total e Área habitável média.
   - Gráficos: Evolução mensal (volume + preço médio), distribuição reformados vs não reformados e preço médio por qualidade geral (1–10).
2. **Bairros e Características (`bairros_caracteristicas`)**
   - Segmentadores: Bairro, Ano da venda e Tipo de edificação.
   - Gráficos: Preço médio por bairro, Preço médio/sq ft por bairro, dispersão Área habitável vs Preço de venda (colorido por reforma) e tabela resumo detalhada por bairro.
3. **Desempenho do Modelo ML (`desempenho_ml`)**
   - KPIs: RMSE, MAE, R², raio da faixa empírica q90 e redução de RMSE vs baseline (holdout).
   - Gráficos: Comparação RMSE médio em validação cruzada (5-fold), Top 15 importância por permutação, dispersão Valores reais vs previstos (holdout), tabela comparativa vs baseline e tabela de sensibilidade a outliers.

## Medidas DAX principais

Todas as 22 medidas estão na tabela `_Medidas` (e espelhadas em `powerbi/dax/medidas.dax`), organizadas nas pastas:
- **Mercado:** `Total de Vendas`, `Volume Financeiro Total`, `Preco Medio`, `Preco Mediano`, `Preco Medio por Sq Ft`, `Qualidade Media`, `Area Habitavel Media`, `Idade Media da Casa`
- **Reformas:** `Total Imoveis Reformados`, `Pct Imoveis Reformados`, `Preco Medio Reformados`, `Preco Medio Nao Reformados`
- **Bairros e Qualidade:** `Ranking Bairro Preco Medio`, `Diferenca Pct vs Media Geral`
- **Temporal:** `Preco Medio Mes Anterior`, `Variacao Mensal Preco Medio`
- **Machine Learning:** `RMSE Teste Selecionado`, `MAE Teste Selecionado`, `R2 Teste Selecionado`, `Raio Faixa Empirica q90`, `Reducao RMSE vs Baseline`, `Cobertura Faixa q90 Holdout`

## Ressalvas de interpretação

- A comparação entre imóveis reformados e não reformados é **descritiva** e não demonstra efeito causal de reforma sobre o preço.
- A importância por permutação mede sensibilidade preditiva no modelo, **não causalidade** nem contribuição percentual direta ao preço.
- A faixa empírica q90 é baseada nos erros absolutos do holdout; **não é intervalo de confiança estatístico** nem garantia individual.
- Valores monetários permanecem na moeda original do dataset (**US$**).
- Os arquivos `.pbip`, TMDL e PBIR foram validados estruturalmente em código; ao abrir no Power BI Desktop pela primeira vez, revise o ajuste visual de fontes, rótulos e legendas na sua resolução de tela e salve se desejar ajustar o layout.
