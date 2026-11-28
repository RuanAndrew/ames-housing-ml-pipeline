CREATE INDEX IF NOT EXISTS idx_localizacao_bairro ON localizacao (bairro_id);
CREATE INDEX IF NOT EXISTS idx_vendas_imovel ON vendas (imovel_id);
CREATE INDEX IF NOT EXISTS idx_vendas_ano_mes ON vendas (ano_venda, mes_venda);
CREATE INDEX IF NOT EXISTS idx_vendas_ano_preco ON vendas (ano_venda, preco_venda);
CREATE INDEX IF NOT EXISTS idx_qualidade_geral ON qualidade_estrutura (qualidade_geral);

ANALYZE bairros;
ANALYZE localizacao;
ANALYZE imoveis;
ANALYZE qualidade_estrutura;
ANALYZE vendas;

-- View consolidada para dashboard e consultas exploratorias.
CREATE OR REPLACE VIEW vw_imoveis_dashboard AS
SELECT
    i.imovel_id,
    b.bairro_id,
    b.nome_bairro AS bairro,
    l.zoneamento,
    l.tipo_rua,
    l.formato_lote,
    l.contorno_terreno,
    l.configuracao_lote,
    i.classe_imovel,
    i.area_lote_sqft,
    i.tipo_edificacao,
    i.estilo_casa,
    q.qualidade_geral,
    q.condicao_geral,
    q.ano_construcao,
    q.ano_reforma,
    q.area_utilizada_acima_solo,
    q.area_total_porao,
    q.area_garagem_sqft,
    q.capacidade_garagem_carros,
    q.quantidade_lareiras,
    (q.ano_reforma > q.ano_construcao) AS foi_reformado,
    v.venda_id,
    v.mes_venda,
    v.ano_venda,
    v.tipo_venda,
    v.condicao_venda,
    v.preco_venda,
    ROUND(v.preco_venda / NULLIF(q.area_utilizada_acima_solo, 0), 2)
        AS preco_por_sqft
FROM imoveis i
INNER JOIN localizacao l ON i.localizacao_id = l.localizacao_id
INNER JOIN bairros b ON l.bairro_id = b.bairro_id
INNER JOIN qualidade_estrutura q ON i.imovel_id = q.imovel_id
INNER JOIN vendas v ON i.imovel_id = v.imovel_id;


CREATE OR REPLACE VIEW vw_kpis_gerais AS
WITH base AS (
    SELECT imovel_id, preco_venda, preco_por_sqft,
           qualidade_geral, foi_reformado
    FROM vw_imoveis_dashboard
)
SELECT
    COUNT(*) AS total_vendas,
    ROUND(AVG(preco_venda), 2) AS preco_medio,
    ROUND(PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY preco_venda)::NUMERIC, 2)
        AS preco_mediano,
    ROUND(AVG(preco_por_sqft), 2) AS preco_medio_por_sqft,
    ROUND(AVG(qualidade_geral), 2) AS qualidade_media,
    (SELECT COUNT(*) FROM base WHERE foi_reformado IS TRUE)
        AS total_imoveis_reformados,
    ROUND(
        100.0 * (SELECT COUNT(*) FROM base WHERE foi_reformado IS TRUE)
        / NULLIF(COUNT(*), 0), 2
    ) AS percentual_reformados
FROM base;


CREATE OR REPLACE VIEW vw_preco_por_qualidade AS
WITH media_geral AS (
    SELECT AVG(preco_venda) AS preco_medio_geral
    FROM vw_imoveis_dashboard
),
resumo AS (
    SELECT
        qualidade_geral,
        COUNT(*) AS quantidade_imoveis,
        ROUND(AVG(preco_venda), 2) AS preco_medio,
        ROUND(
            PERCENTILE_CONT(0.5)
            WITHIN GROUP (ORDER BY preco_venda)::NUMERIC,
            2
        ) AS preco_mediano,
        ROUND(AVG(preco_por_sqft), 2) AS preco_medio_por_sqft
    FROM vw_imoveis_dashboard
    WHERE qualidade_geral IS NOT NULL
    GROUP BY qualidade_geral
),
comparativo AS (
    SELECT
        r.*,
        m.preco_medio_geral,
        DENSE_RANK() OVER (
            ORDER BY r.preco_medio DESC
        ) AS ranking_preco
    FROM resumo r
    CROSS JOIN media_geral m
)
SELECT
    qualidade_geral,
    quantidade_imoveis,
    preco_medio,
    preco_mediano,
    preco_medio_por_sqft,
    ranking_preco,
    ROUND(
        100.0 * (preco_medio - preco_medio_geral)
        / NULLIF(preco_medio_geral, 0),
        2
    ) AS diferenca_percentual_media
FROM comparativo;


CREATE OR REPLACE VIEW vw_valorizacao_reforma AS
WITH base AS (
    SELECT ano_construcao, ano_reforma, foi_reformado,
           preco_venda, preco_por_sqft
    FROM vw_imoveis_dashboard
    WHERE ano_reforma IS NOT NULL
),
resumo AS (
    SELECT
        ano_reforma,
        foi_reformado,
        COUNT(*) AS quantidade_imoveis,
        ROUND(AVG(preco_venda), 2) AS preco_medio,
        ROUND(AVG(preco_por_sqft), 2) AS preco_medio_por_sqft
    FROM base
    GROUP BY ano_reforma, foi_reformado
),
comparativo AS (
    SELECT *,
           LAG(preco_medio) OVER (
               PARTITION BY foi_reformado ORDER BY ano_reforma
           ) AS preco_medio_ano_anterior
    FROM resumo
)
SELECT
    ano_reforma,
    foi_reformado,
    quantidade_imoveis,
    preco_medio,
    preco_medio_por_sqft,
    preco_medio_ano_anterior,
    ROUND(preco_medio - preco_medio_ano_anterior, 2)
        AS variacao_preco_absoluta
FROM comparativo;


CREATE OR REPLACE VIEW vw_ranking_bairros AS
WITH resumo_bairros AS (
    SELECT
        bairro_id,
        bairro,
        COUNT(*) AS quantidade_imoveis,
        ROUND(AVG(preco_venda), 2) AS preco_medio,
        ROUND(PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY preco_venda)::NUMERIC, 2)
            AS preco_mediano,
        ROUND(AVG(preco_por_sqft), 2) AS preco_medio_por_sqft
    FROM vw_imoveis_dashboard
    GROUP BY bairro_id, bairro
)
SELECT
    bairro_id,
    bairro,
    quantidade_imoveis,
    preco_medio,
    preco_mediano,
    preco_medio_por_sqft,
    DENSE_RANK() OVER (ORDER BY preco_medio DESC) AS ranking_preco_medio,
    DENSE_RANK() OVER (
        ORDER BY preco_medio_por_sqft DESC NULLS LAST
    ) AS ranking_preco_por_sqft
FROM resumo_bairros;


CREATE OR REPLACE VIEW vw_evolucao_vendas AS
WITH resumo_mensal AS (
    SELECT
        ano_venda,
        mes_venda,
        COUNT(*) AS quantidade_vendas,
        ROUND(AVG(preco_venda), 2) AS preco_medio,
        ROUND(SUM(preco_venda), 2) AS volume_financeiro
    FROM vendas
    WHERE ano_venda IS NOT NULL AND mes_venda IS NOT NULL
    GROUP BY ano_venda, mes_venda
),
indicadores AS (
    SELECT *,
           LAG(preco_medio) OVER (ORDER BY ano_venda, mes_venda)
               AS preco_medio_mes_anterior,
           AVG(preco_medio) OVER (
               ORDER BY ano_venda, mes_venda
               ROWS BETWEEN 2 PRECEDING AND CURRENT ROW
           ) AS media_movel_3_meses
    FROM resumo_mensal
)
SELECT
    ano_venda,
    mes_venda,
    quantidade_vendas,
    preco_medio,
    volume_financeiro,
    preco_medio_mes_anterior,
    media_movel_3_meses,
    ROUND(
        100.0 * (preco_medio - preco_medio_mes_anterior)
        / NULLIF(preco_medio_mes_anterior, 0), 2
    ) AS variacao_percentual_mensal
FROM indicadores;


CREATE OR REPLACE VIEW vw_imoveis_acima_media_bairro AS
SELECT
    d.imovel_id,
    d.bairro,
    d.preco_venda,
    d.qualidade_geral,
    d.area_utilizada_acima_solo,
    d.preco_por_sqft
FROM vw_imoveis_dashboard d
WHERE d.preco_venda > (
    SELECT AVG(d2.preco_venda)
    FROM vw_imoveis_dashboard d2
    WHERE d2.bairro_id = d.bairro_id
);

WITH indicadores_bairro AS (
    SELECT
        b.nome_bairro AS bairro,
        q.qualidade_geral,
        COUNT(*) AS quantidade_imoveis,
        AVG(v.preco_venda) AS preco_medio
    FROM vendas v
    INNER JOIN imoveis i ON v.imovel_id = i.imovel_id
    INNER JOIN localizacao l ON i.localizacao_id = l.localizacao_id
    INNER JOIN bairros b ON l.bairro_id = b.bairro_id
    INNER JOIN qualidade_estrutura q ON i.imovel_id = q.imovel_id
    GROUP BY b.nome_bairro, q.qualidade_geral
)
SELECT bairro, qualidade_geral, quantidade_imoveis,
       ROUND(preco_medio, 2) AS preco_medio
FROM indicadores_bairro
ORDER BY bairro, qualidade_geral DESC;


SELECT bairro, preco_medio, quantidade_imoveis
FROM vw_ranking_bairros
WHERE preco_medio > (
    SELECT AVG(preco_venda) FROM vw_imoveis_dashboard
)
ORDER BY preco_medio DESC;


SELECT
    imovel_id,
    bairro,
    preco_venda,
    ROW_NUMBER() OVER (
        PARTITION BY bairro ORDER BY preco_venda DESC
    ) AS ranking_no_bairro
FROM vw_imoveis_dashboard;


EXPLAIN (ANALYZE, BUFFERS)
SELECT
    b.nome_bairro,
    v.ano_venda,
    v.preco_venda,
    q.qualidade_geral,
    q.area_utilizada_acima_solo
FROM vendas v
INNER JOIN imoveis i ON v.imovel_id = i.imovel_id
INNER JOIN localizacao l ON i.localizacao_id = l.localizacao_id
INNER JOIN bairros b ON l.bairro_id = b.bairro_id
INNER JOIN qualidade_estrutura q ON i.imovel_id = q.imovel_id
WHERE b.nome_bairro = 'NAmes'
  AND v.ano_venda BETWEEN 2007 AND 2010
  AND v.preco_venda >= 150000
ORDER BY v.preco_venda DESC;