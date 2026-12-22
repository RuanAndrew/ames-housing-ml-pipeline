-- Views analíticas em modelo estrela (Star Schema) otimizadas para Power BI.
-- Executar após sql/schema.sql, carga do ETL (src/etl.py) e sql/analytics.sql.
-- Estas views são exclusivamente de leitura e não alteram as tabelas nem o treinamento de ML.

CREATE OR REPLACE VIEW vw_pbi_dim_bairros AS
SELECT
    b.bairro_id,
    b.nome_bairro AS bairro
FROM bairros b;


CREATE OR REPLACE VIEW vw_pbi_dim_localizacao AS
SELECT
    i.imovel_id,
    l.localizacao_id,
    l.bairro_id,
    b.nome_bairro AS bairro,
    l.zoneamento,
    l.tipo_rua,
    l.tipo_beco,
    l.formato_lote,
    l.contorno_terreno,
    l.servicos_disponiveis,
    l.configuracao_lote,
    l.inclinacao_lote,
    l.condicao_proximidade_1,
    l.condicao_proximidade_2
FROM imoveis i
INNER JOIN localizacao l ON i.localizacao_id = l.localizacao_id
INNER JOIN bairros b ON l.bairro_id = b.bairro_id;


CREATE OR REPLACE VIEW vw_pbi_dim_calendario AS
WITH limites AS (
    SELECT
        MAKE_DATE(MIN(ano_venda)::INTEGER, 1, 1) AS data_inicio,
        MAKE_DATE(MAX(ano_venda)::INTEGER, 12, 1) AS data_fim
    FROM vendas
    WHERE ano_venda IS NOT NULL
),
meses AS (
    SELECT GENERATE_SERIES(data_inicio, data_fim, INTERVAL '1 month')::DATE AS data_referencia
    FROM limites
    WHERE data_inicio IS NOT NULL AND data_fim IS NOT NULL
)
SELECT
    data_referencia,
    EXTRACT(YEAR FROM data_referencia)::INTEGER AS ano,
    EXTRACT(QUARTER FROM data_referencia)::INTEGER AS trimestre,
    EXTRACT(MONTH FROM data_referencia)::INTEGER AS mes_numero,
    CASE EXTRACT(MONTH FROM data_referencia)::INTEGER
        WHEN 1 THEN 'Jan'
        WHEN 2 THEN 'Fev'
        WHEN 3 THEN 'Mar'
        WHEN 4 THEN 'Abr'
        WHEN 5 THEN 'Mai'
        WHEN 6 THEN 'Jun'
        WHEN 7 THEN 'Jul'
        WHEN 8 THEN 'Ago'
        WHEN 9 THEN 'Set'
        WHEN 10 THEN 'Out'
        WHEN 11 THEN 'Nov'
        WHEN 12 THEN 'Dez'
    END AS mes_nome,
    TO_CHAR(data_referencia, 'YYYY-MM') AS ano_mes,
    (EXTRACT(YEAR FROM data_referencia)::INTEGER * 100
        + EXTRACT(MONTH FROM data_referencia)::INTEGER) AS ano_mes_ordem,
    'T' || EXTRACT(QUARTER FROM data_referencia)::TEXT AS trimestre_label
FROM meses
ORDER BY data_referencia;


CREATE OR REPLACE VIEW vw_pbi_fato_vendas AS
SELECT
    v.venda_id,
    i.imovel_id,
    l.bairro_id,
    CASE
        WHEN v.ano_venda IS NOT NULL AND v.mes_venda BETWEEN 1 AND 12
            THEN MAKE_DATE(v.ano_venda::INTEGER, v.mes_venda::INTEGER, 1)
        ELSE NULL
    END AS data_referencia,
    v.ano_venda,
    v.mes_venda,
    v.tipo_venda,
    v.condicao_venda,
    v.preco_venda::NUMERIC(14, 2) AS preco_venda,
    i.classe_imovel,
    i.area_lote_sqft,
    i.tipo_edificacao,
    i.estilo_casa,
    q.qualidade_geral,
    q.condicao_geral,
    q.ano_construcao,
    q.ano_reforma,
    (q.ano_reforma > q.ano_construcao) AS foi_reformado,
    CASE
        WHEN v.ano_venda IS NOT NULL AND q.ano_construcao IS NOT NULL
            THEN (v.ano_venda - q.ano_construcao)
        ELSE NULL
    END AS idade_casa,
    CASE
        WHEN v.ano_venda IS NOT NULL AND q.ano_reforma IS NOT NULL
            THEN (v.ano_venda - q.ano_reforma)
        ELSE NULL
    END AS anos_desde_reforma,
    q.area_utilizada_acima_solo,
    q.area_total_porao,
    q.area_garagem_sqft,
    q.capacidade_garagem_carros,
    q.quartos_acima_solo,
    q.banheiros_completos_acima_solo,
    q.banheiros_meio_acima_solo,
    q.quantidade_lareiras,
    q.ar_central,
    q.qualidade_cozinha,
    ROUND(v.preco_venda / NULLIF(q.area_utilizada_acima_solo, 0), 2)::NUMERIC(14, 2)
        AS preco_por_sqft
FROM imoveis i
INNER JOIN localizacao l ON i.localizacao_id = l.localizacao_id
INNER JOIN qualidade_estrutura q ON i.imovel_id = q.imovel_id
INNER JOIN vendas v ON i.imovel_id = v.imovel_id;
