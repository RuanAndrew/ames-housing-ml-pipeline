from __future__ import annotations

import os

import pytest
from sqlalchemy import create_engine, inspect, text

@pytest.fixture(scope="module")
def db_engine():
    url = os.getenv("AMES_TEST_DATABASE_URL")
    if not url:
        pytest.skip("Defina AMES_TEST_DATABASE_URL para habilitar testes PostgreSQL.")

    engine = create_engine(url, pool_pre_ping=True)
    try:
        with engine.connect() as connection:
            connection.execute(text("SELECT 1"))
        yield engine
    finally:
        engine.dispose()

@pytest.mark.integration
def test_relational_tables_exist(db_engine) -> None:
    tables = set(inspect(db_engine).get_table_names(schema="public"))
    expected = {
        "bairros",
        "localizacao",
        "imoveis",
        "qualidade_estrutura",
        "vendas",
    }
    assert expected.issubset(tables)

@pytest.mark.integration
def test_analytics_views_exist(db_engine) -> None:
    views = set(inspect(db_engine).get_view_names(schema="public"))
    expected = {
        "vw_imoveis_dashboard",
        "vw_kpis_gerais",
        "vw_preco_por_qualidade",
        "vw_valorizacao_reforma",
        "vw_ranking_bairros",
        "vw_evolucao_vendas",
        "vw_imoveis_acima_media_bairro",
    }
    assert expected.issubset(views)

@pytest.mark.integration
def test_dashboard_view_preserves_property_count(db_engine) -> None:
    with db_engine.connect() as connection:
        property_count = connection.execute(
            text("SELECT COUNT(*) FROM public.imoveis")
        ).scalar_one()
        dashboard_count = connection.execute(
            text("SELECT COUNT(*) FROM public.vw_imoveis_dashboard")
        ).scalar_one()

    assert dashboard_count == property_count

@pytest.mark.integration
def test_dashboard_kpi_has_sales(db_engine) -> None:
    with db_engine.connect() as connection:
        total_sales = connection.execute(
            text("SELECT total_vendas FROM public.vw_kpis_gerais")
        ).scalar_one()

    assert total_sales > 0
