from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd
import pytest

from src.config import PROJECT_ROOT
from src.export_powerbi import (
    build_calendar_frame,
    build_market_tables_from_raw,
    build_ml_tables,
    export_market_from_csv,
    export_ml_artifacts,
)

POWERBI_DIR = PROJECT_ROOT / "powerbi"
MODEL_DIR = POWERBI_DIR / "AmesHousing.SemanticModel" / "definition"
REPORT_DIR = POWERBI_DIR / "AmesHousing.Report" / "definition"


def _sample_raw_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Order": [1, 2, 3],
            "Neighborhood": ["NAmes", "CollgCr", "NAmes"],
            "MS Zoning": ["RL", "RL", "RM"],
            "Street": ["Pave", "Pave", "Pave"],
            "Lot Shape": ["Reg", "IR1", "Reg"],
            "MS SubClass": [20, 60, 50],
            "Lot Area": [10000, 8500, 7200],
            "Bldg Type": ["1Fam", "1Fam", "1Fam"],
            "House Style": ["1Story", "2Story", "1.5Fin"],
            "Overall Qual": [6, 8, 5],
            "Overall Cond": [5, 5, 7],
            "Year Built": [1960, 2003, 1950],
            "Year Remod/Add": [1960, 2004, 1995],
            "Gr Liv Area": [1500, 2000, 1200],
            "Total Bsmt SF": [1000, 900, 800],
            "Garage Area": [480, 550, 300],
            "Garage Cars": [2, 2, 1],
            "Bedroom AbvGr": [3, 3, 2],
            "Full Bath": [1, 2, 1],
            "Half Bath": [0, 1, 0],
            "Fireplaces": [1, 1, 0],
            "Central Air": ["Y", "Y", "N"],
            "Kitchen Qual": ["TA", "Gd", "TA"],
            "Mo Sold": [5, 7, 11],
            "Yr Sold": [2008, 2009, 2010],
            "Sale Type": ["WD", "WD", "WD"],
            "Sale Condition": ["Normal", "Normal", "Normal"],
            "SalePrice": [150000, 250000, 0],  # registro 3 invalido (<= 0)
        }
    )


def _parse_tmdl_symbols() -> dict[str, set[str]]:
    """Extrai colunas e medidas declaradas nos arquivos .tmdl."""
    symbols: dict[str, set[str]] = {}
    for tmdl_path in (MODEL_DIR / "tables").glob("*.tmdl"):
        table_name = tmdl_path.stem
        items: set[str] = set()
        for line in tmdl_path.read_text(encoding="utf-8").splitlines():
            col_match = re.match(r"^\tcolumn\s+(?:'([^']+)'|([^\s]+))", line)
            if col_match:
                items.add(col_match.group(1) or col_match.group(2))
            meas_match = re.match(r"^\tmeasure\s+(?:'([^']+)'|([^\s=]+))", line)
            if meas_match:
                items.add(meas_match.group(1) or meas_match.group(2))
        symbols[table_name] = items
    return symbols


def _collect_field_refs(obj, refs: list[tuple[str, str]]) -> None:
    if isinstance(obj, dict):
        for kind in ("Column", "Measure"):
            if kind in obj and isinstance(obj[kind], dict):
                node = obj[kind]
                entity = node.get("Expression", {}).get("SourceRef", {}).get("Entity")
                prop = node.get("Property")
                if entity and prop:
                    refs.append((entity, prop))
        for value in obj.values():
            _collect_field_refs(value, refs)
    elif isinstance(obj, list):
        for item in obj:
            _collect_field_refs(item, refs)


def test_build_calendar_frame_generates_complete_months() -> None:
    cal = build_calendar_frame(pd.Series([2008, 2010]))
    assert len(cal) == 36
    assert cal["ano_mes"].iloc[0] == "2008-01"
    assert cal["ano_mes"].iloc[-1] == "2010-12"
    assert cal["mes_nome"].iloc[0] == "Jan"
    assert cal["mes_nome"].iloc[-1] == "Dez"
    assert build_calendar_frame(pd.Series([], dtype="float64")).empty


def test_build_market_tables_from_raw_filters_and_derives_columns(tmp_path: Path) -> None:
    tables = build_market_tables_from_raw(_sample_raw_df())
    assert set(tables.keys()) == {
        "dim_bairros.csv",
        "dim_localizacao.csv",
        "dim_calendario.csv",
        "fato_vendas.csv",
    }

    fato = tables["fato_vendas.csv"]
    assert len(fato) == 2
    assert list(fato["foi_reformado"]) == [False, True]
    assert list(fato["idade_casa"]) == [48, 6]
    assert list(fato["anos_desde_reforma"]) == [48, 5]
    assert list(fato["preco_por_sqft"]) == [100.0, 125.0]
    assert set(fato["bairro_id"]).issubset(set(tables["dim_bairros.csv"]["bairro_id"]))

    raw_csv = tmp_path / "sample.csv"
    _sample_raw_df().to_csv(raw_csv, index=False)
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    exported = export_market_from_csv(out_dir, raw_csv)
    assert len(exported) == 4
    for name in exported:
        assert (out_dir / name).is_file()


def test_build_ml_tables_from_project_artifacts(tmp_path: Path) -> None:
    tables = build_ml_tables(PROJECT_ROOT / "artifacts")
    assert set(tables.keys()) == {
        "ml_metricas.csv",
        "ml_comparacao_cv.csv",
        "ml_importancia_permutacao.csv",
        "ml_previsoes_teste.csv",
        "ml_sensibilidade_outliers.csv",
    }

    metricas = tables["ml_metricas.csv"]
    assert len(metricas) == 2
    sel = metricas.loc[metricas["papel"] == "Selecionado"].iloc[0]
    assert sel["reducao_rmse_vs_baseline_pct"] > 70
    assert sel["r2"] > 0.9

    perm = tables["ml_importancia_permutacao.csv"]
    assert perm.iloc[0]["ranking"] == 1
    assert perm.iloc[0]["importancia_media"] >= perm.iloc[1]["importancia_media"]

    preds = tables["ml_previsoes_teste.csv"]
    assert {"erro_absoluto", "erro_percentual", "dentro_faixa_q90"}.issubset(preds.columns)
    coverage = preds["dentro_faixa_q90"].mean()
    assert 0.85 <= coverage <= 0.95

    out_dir = tmp_path / "ml_out"
    out_dir.mkdir()
    exported = export_ml_artifacts(out_dir, PROJECT_ROOT / "artifacts")
    assert len(exported) == 5


def test_sql_powerbi_defines_star_schema_views() -> None:
    sql_text = (PROJECT_ROOT / "sql" / "powerbi.sql").read_text(encoding="utf-8")
    for view_name in (
        "vw_pbi_dim_bairros",
        "vw_pbi_dim_localizacao",
        "vw_pbi_dim_calendario",
        "vw_pbi_fato_vendas",
    ):
        assert f"CREATE OR REPLACE VIEW {view_name}" in sql_text


def test_pbip_json_and_tmdl_references_are_valid() -> None:
    json_files = sorted(POWERBI_DIR.rglob("*.json")) + [
        POWERBI_DIR / "AmesHousing.pbip",
        POWERBI_DIR / "AmesHousing.SemanticModel" / "definition.pbism",
        POWERBI_DIR / "AmesHousing.Report" / "definition.pbir",
    ]
    for path in json_files:
        json.loads(path.read_text(encoding="utf-8"))

    pbip = json.loads((POWERBI_DIR / "AmesHousing.pbip").read_text(encoding="utf-8"))
    report_path = POWERBI_DIR / pbip["artifacts"][0]["report"]["path"]
    assert report_path.is_dir()

    pbir = json.loads((report_path / "definition.pbir").read_text(encoding="utf-8"))
    model_path = (report_path / pbir["datasetReference"]["byPath"]["path"]).resolve()
    assert (model_path / "definition.pbism").is_file()

    symbols = _parse_tmdl_symbols()
    assert "_Medidas" in symbols
    assert "fato_vendas" in symbols

    # Confere que todas as tabelas declaradas em model.tmdl possuem arquivo .tmdl
    model_tmdl = (MODEL_DIR / "model.tmdl").read_text(encoding="utf-8")
    ref_tables = re.findall(r"^ref table\s+([^\s]+)", model_tmdl, flags=re.MULTILINE)
    assert set(ref_tables) == set(symbols.keys())

    # Confere páginas, limites 1280x720, ausência de sobreposição e bindings TMDL
    pages_meta = json.loads((REPORT_DIR / "pages" / "pages.json").read_text(encoding="utf-8"))
    assert len(pages_meta["pageOrder"]) == 3
    assert pages_meta["activePageName"] in pages_meta["pageOrder"]

    for page_id in pages_meta["pageOrder"]:
        page_dir = REPORT_DIR / "pages" / page_id
        page_json = json.loads((page_dir / "page.json").read_text(encoding="utf-8"))
        pw, ph = page_json["width"], page_json["height"]

        boxes: list[tuple[str, int, int, int, int]] = []
        for visual_path in sorted((page_dir / "visuals").glob("*/visual.json")):
            visual = json.loads(visual_path.read_text(encoding="utf-8"))
            pos = visual["position"]
            x, y, w, h = pos["x"], pos["y"], pos["width"], pos["height"]
            assert x >= 0 and y >= 0 and x + w <= pw and y + h <= ph, (
                f"Visual fora da pagina em {visual_path}"
            )
            boxes.append((visual["name"], x, y, x + w, y + h))

            refs: list[tuple[str, str]] = []
            _collect_field_refs(visual, refs)
            for entity, prop in refs:
                assert entity in symbols, f"Tabela inexistente '{entity}' em {visual_path}"
                assert prop in symbols[entity], (
                    f"Coluna/medida inexistente '{entity}[{prop}]' em {visual_path}"
                )

        for i in range(len(boxes)):
            n1, x1a, y1a, x1b, y1b = boxes[i]
            for j in range(i + 1, len(boxes)):
                n2, x2a, y2a, x2b, y2b = boxes[j]
                overlaps = x1a < x2b and x1b > x2a and y1a < y2b and y1b > y2a
                assert not overlaps, f"Sobreposicao entre '{n1}' e '{n2}' na pagina '{page_id}'"
