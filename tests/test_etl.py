from __future__ import annotations

import pandas as pd

from src.etl import _source_property_id, build_insert_rows


def _source() -> pd.DataFrame:
    df = pd.DataFrame(
        {
            "Order": [1, 2],
            "SalePrice": [100_000, 200_000],
            "Neighborhood": ["NAmes", "CollgCr"],
            "Overall Qual": [5, 7],
            "Mo Sold": [5, 6],
            "Yr Sold": [2008, 2009],
        }
    )
    df["_imovel_id"] = _source_property_id(df)
    return df


def test_build_insert_rows_links_ids_and_neighborhoods() -> None:
    rows = build_insert_rows(_source(), {"NAmes": 10, "CollgCr": 20})

    assert [r["localizacao_id"] for r in rows["localizacao"]] == [1, 2]
    assert [r["bairro_id"] for r in rows["localizacao"]] == [10, 20]
    assert rows["imoveis"][1]["localizacao_id"] == rows["imoveis"][1]["imovel_id"] == 2


def test_build_insert_rows_maps_values_and_missing_columns() -> None:
    rows = build_insert_rows(_source(), {"NAmes": 10, "CollgCr": 20})

    assert rows["qualidade_estrutura"][0]["qualidade_geral"] == 5
    assert rows["qualidade_estrutura"][0]["ar_central"] is None  # coluna ausente
    assert rows["vendas"][1]["preco_venda"] == 200_000.0
    assert rows["vendas"][1]["ano_venda"] == 2009