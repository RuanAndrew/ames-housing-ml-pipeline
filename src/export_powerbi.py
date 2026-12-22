from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sqlalchemy import create_engine, text

from src.config import PROJECT_ROOT, settings
from src.etl import _source_property_id, _text, _number, _boolean

DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data" / "powerbi"

MONTH_NAMES_PT = {
    1: "Jan",
    2: "Fev",
    3: "Mar",
    4: "Abr",
    5: "Mai",
    6: "Jun",
    7: "Jul",
    8: "Ago",
    9: "Set",
    10: "Out",
    11: "Nov",
    12: "Dez",
}

MARKET_VIEWS: dict[str, str] = {
    "dim_bairros.csv": "SELECT * FROM vw_pbi_dim_bairros ORDER BY bairro_id",
    "dim_localizacao.csv": "SELECT * FROM vw_pbi_dim_localizacao ORDER BY imovel_id",
    "dim_calendario.csv": "SELECT * FROM vw_pbi_dim_calendario ORDER BY data_referencia",
    "fato_vendas.csv": "SELECT * FROM vw_pbi_fato_vendas ORDER BY imovel_id",
}


def build_calendar_frame(years: pd.Series) -> pd.DataFrame:
    """Constroi uma dimensao calendario mensal cobrindo os anos presentes nas vendas."""
    valid_years = pd.to_numeric(years, errors="coerce").dropna().astype(int)
    if valid_years.empty:
        return pd.DataFrame(
            columns=[
                "data_referencia",
                "ano",
                "trimestre",
                "mes_numero",
                "mes_nome",
                "ano_mes",
                "ano_mes_ordem",
                "trimestre_label",
            ]
        )

    start = pd.Timestamp(year=int(valid_years.min()), month=1, day=1)
    end = pd.Timestamp(year=int(valid_years.max()), month=12, day=1)
    dates = pd.date_range(start=start, end=end, freq="MS")

    return pd.DataFrame(
        {
            "data_referencia": dates.strftime("%Y-%m-%d"),
            "ano": dates.year.astype(int),
            "trimestre": dates.quarter.astype(int),
            "mes_numero": dates.month.astype(int),
            "mes_nome": [MONTH_NAMES_PT[int(m)] for m in dates.month],
            "ano_mes": dates.strftime("%Y-%m"),
            "ano_mes_ordem": (dates.year * 100 + dates.month).astype(int),
            "trimestre_label": [f"T{int(q)}" for q in dates.quarter],
        }
    )


def build_market_tables_from_raw(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Transforma o CSV bruto do Ames Housing no mesmo schema estrela de sql/powerbi.sql."""
    required = {settings.target, "Neighborhood"}
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"Colunas obrigatorias ausentes no CSV: {missing}")

    source = df.copy()
    source[settings.target] = pd.to_numeric(source[settings.target], errors="coerce")
    source = source.dropna(subset=[settings.target])
    source = source.loc[source[settings.target] > 0].copy()
    if source.empty:
        raise ValueError("Nao ha vendas validas no CSV informado.")

    source["_imovel_id"] = _source_property_id(source)
    source["_bairro"] = source["Neighborhood"].map(lambda v: _text(v) or "Unknown")

    unique_bairros = sorted(source["_bairro"].unique().tolist())
    bairro_id_map = {name: idx for idx, name in enumerate(unique_bairros, start=1)}

    dim_bairros = pd.DataFrame(
        [{"bairro_id": bairro_id_map[name], "bairro": name} for name in unique_bairros]
    )

    def _col(name: str, converter=None) -> list[Any]:
        if name not in source.columns:
            return [None] * len(source)
        values = source[name].tolist()
        if converter is None:
            return values
        return [converter(v) for v in values]

    imovel_ids = source["_imovel_id"].astype(int).tolist()
    bairro_ids = [bairro_id_map[name] for name in source["_bairro"].tolist()]

    dim_localizacao = pd.DataFrame(
        {
            "imovel_id": imovel_ids,
            "localizacao_id": imovel_ids,
            "bairro_id": bairro_ids,
            "bairro": source["_bairro"].tolist(),
            "zoneamento": _col("MS Zoning", _text),
            "tipo_rua": _col("Street", _text),
            "tipo_beco": _col("Alley", _text),
            "formato_lote": _col("Lot Shape", _text),
            "contorno_terreno": _col("Land Contour", _text),
            "servicos_disponiveis": _col("Utilities", _text),
            "configuracao_lote": _col("Lot Config", _text),
            "inclinacao_lote": _col("Land Slope", _text),
            "condicao_proximidade_1": _col("Condition 1", _text),
            "condicao_proximidade_2": _col("Condition 2", _text),
        }
    )

    ano_venda = _col("Yr Sold", lambda v: _number(v, integer=True))
    mes_venda = _col("Mo Sold", lambda v: _number(v, integer=True))
    ano_construcao = _col("Year Built", lambda v: _number(v, integer=True))
    ano_reforma = _col("Year Remod/Add", lambda v: _number(v, integer=True))
    area_util = _col("Gr Liv Area", lambda v: _number(v, integer=True))
    preco_venda = _col(settings.target, _number)

    data_referencia = [
        f"{int(y):04d}-{int(m):02d}-01"
        if y is not None and m is not None and 1 <= int(m) <= 12
        else None
        for y, m in zip(ano_venda, mes_venda)
    ]
    foi_reformado = [
        (r > c) if r is not None and c is not None else None
        for r, c in zip(ano_reforma, ano_construcao)
    ]
    idade_casa = [
        (y - c) if y is not None and c is not None else None
        for y, c in zip(ano_venda, ano_construcao)
    ]
    anos_desde_reforma = [
        (y - r) if y is not None and r is not None else None
        for y, r in zip(ano_venda, ano_reforma)
    ]
    preco_por_sqft = [
        round(float(p) / float(a), 2) if p is not None and a is not None and a > 0 else None
        for p, a in zip(preco_venda, area_util)
    ]

    fato_vendas = pd.DataFrame(
        {
            "venda_id": list(range(1, len(source) + 1)),
            "imovel_id": imovel_ids,
            "bairro_id": bairro_ids,
            "data_referencia": data_referencia,
            "ano_venda": ano_venda,
            "mes_venda": mes_venda,
            "tipo_venda": _col("Sale Type", _text),
            "condicao_venda": _col("Sale Condition", _text),
            "preco_venda": [round(float(p), 2) for p in preco_venda],
            "classe_imovel": _col("MS SubClass", lambda v: _number(v, integer=True)),
            "area_lote_sqft": _col("Lot Area", lambda v: _number(v, integer=True)),
            "tipo_edificacao": _col("Bldg Type", _text),
            "estilo_casa": _col("House Style", _text),
            "qualidade_geral": _col("Overall Qual", lambda v: _number(v, integer=True)),
            "condicao_geral": _col("Overall Cond", lambda v: _number(v, integer=True)),
            "ano_construcao": ano_construcao,
            "ano_reforma": ano_reforma,
            "foi_reformado": foi_reformado,
            "idade_casa": idade_casa,
            "anos_desde_reforma": anos_desde_reforma,
            "area_utilizada_acima_solo": area_util,
            "area_total_porao": _col("Total Bsmt SF", lambda v: _number(v, integer=True)),
            "area_garagem_sqft": _col("Garage Area", lambda v: _number(v, integer=True)),
            "capacidade_garagem_carros": _col(
                "Garage Cars", lambda v: _number(v, integer=True)
            ),
            "quartos_acima_solo": _col("Bedroom AbvGr", lambda v: _number(v, integer=True)),
            "banheiros_completos_acima_solo": _col(
                "Full Bath", lambda v: _number(v, integer=True)
            ),
            "banheiros_meio_acima_solo": _col(
                "Half Bath", lambda v: _number(v, integer=True)
            ),
            "quantidade_lareiras": _col("Fireplaces", lambda v: _number(v, integer=True)),
            "ar_central": _col("Central Air", _boolean),
            "qualidade_cozinha": _col("Kitchen Qual", _text),
            "preco_por_sqft": preco_por_sqft,
        }
    )

    dim_calendario = build_calendar_frame(fato_vendas["ano_venda"])

    return {
        "dim_bairros.csv": dim_bairros,
        "dim_localizacao.csv": dim_localizacao,
        "dim_calendario.csv": dim_calendario,
        "fato_vendas.csv": fato_vendas,
    }


def export_market_from_postgres(output_dir: Path, database_url: str | None = None) -> list[str]:
    """Exporta as views vw_pbi_* do PostgreSQL para arquivos CSV."""
    url = database_url or settings.database_url
    engine = create_engine(url, pool_pre_ping=True)
    exported: list[str] = []
    try:
        with engine.connect() as connection:
            for filename, query in MARKET_VIEWS.items():
                frame = pd.read_sql_query(text(query), connection)
                frame.to_csv(output_dir / filename, index=False, encoding="utf-8")
                exported.append(filename)
    finally:
        engine.dispose()
    return exported


def export_market_from_csv(output_dir: Path, csv_path: Path) -> list[str]:
    """Exporta as tabelas estrela de mercado a partir de um CSV bruto local."""
    raw_df = pd.read_csv(csv_path)
    tables = build_market_tables_from_raw(raw_df)
    exported: list[str] = []
    for filename, frame in tables.items():
        frame.to_csv(output_dir / filename, index=False, encoding="utf-8")
        exported.append(filename)
    return exported


def build_ml_tables(artifacts_dir: Path) -> dict[str, pd.DataFrame]:
    """Le os artefatos de ML e produz DataFrames normalizados para o Power BI."""
    metrics_path = artifacts_dir / "metrics.json"
    metadata_path = artifacts_dir / "metadata.json"
    if not metrics_path.is_file():
        raise FileNotFoundError(f"Arquivo de metricas nao encontrado: {metrics_path}")

    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    metadata: dict[str, Any] = {}
    if metadata_path.is_file():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))

    test_m = metrics.get("test", {})
    base_m = metrics.get("baseline_test", {})
    band_radius = float(
        metrics.get("prediction_band", {}).get(
            "radius", metrics.get("test_absolute_error_q90", np.nan)
        )
    )
    training = metadata.get("training", {})

    base_rmse = base_m.get("RMSE")
    base_mae = base_m.get("MAE")
    sel_rmse = test_m.get("RMSE")
    sel_mae = test_m.get("MAE")

    red_rmse = (
        round((1.0 - float(sel_rmse) / float(base_rmse)) * 100.0, 2)
        if base_rmse and sel_rmse is not None
        else None
    )
    red_mae = (
        round((1.0 - float(sel_mae) / float(base_mae)) * 100.0, 2)
        if base_mae and sel_mae is not None
        else None
    )

    ml_metricas = pd.DataFrame(
        [
            {
                "modelo": metrics.get("selected_model", "Modelo selecionado"),
                "papel": "Selecionado",
                "rmse": sel_rmse,
                "mae": sel_mae,
                "r2": test_m.get("R2"),
                "rmse_cv": metrics.get("cv_rmse"),
                "raio_erro_q90": band_radius if np.isfinite(band_radius) else None,
                "reducao_rmse_vs_baseline_pct": red_rmse,
                "reducao_mae_vs_baseline_pct": red_mae,
                "registros_treino": training.get("train_rows"),
                "registros_teste": training.get("test_rows"),
                "registros_total": training.get("input_rows_after_cleaning"),
                "folds_cv": training.get("cross_validation_splits"),
                "trials_optuna": training.get("optuna_trials_per_model"),
                "random_state": training.get("random_state"),
            },
            {
                "modelo": "DummyRegressor (mediana)",
                "papel": "Baseline",
                "rmse": base_rmse,
                "mae": base_mae,
                "r2": base_m.get("R2"),
                "rmse_cv": None,
                "raio_erro_q90": None,
                "reducao_rmse_vs_baseline_pct": 0.0,
                "reducao_mae_vs_baseline_pct": 0.0,
                "registros_treino": training.get("train_rows"),
                "registros_teste": training.get("test_rows"),
                "registros_total": training.get("input_rows_after_cleaning"),
                "folds_cv": training.get("cross_validation_splits"),
                "trials_optuna": 0,
                "random_state": training.get("random_state"),
            },
        ]
    )

    tables: dict[str, pd.DataFrame] = {"ml_metricas.csv": ml_metricas}

    cv_path = artifacts_dir / "cross_validation_results.csv"
    if cv_path.is_file():
        cv_df = pd.read_csv(cv_path).rename(
            columns={
                "Modelo": "modelo",
                "Abordagem": "abordagem",
                "RMSE medio CV": "rmse_medio_cv",
                "Desvio padrao": "desvio_padrao",
                "RMSE objetivo Optuna": "rmse_objetivo_optuna",
            }
        )
        tables["ml_comparacao_cv.csv"] = cv_df

    perm_path = artifacts_dir / "permutation_importance.csv"
    if perm_path.is_file():
        perm_df = pd.read_csv(perm_path).rename(
            columns={
                "Atributo": "atributo",
                "Importancia media": "importancia_media",
                "Desvio padrao": "desvio_padrao",
            }
        )
        perm_df = perm_df.sort_values("importancia_media", ascending=False).reset_index(
            drop=True
        )
        perm_df.insert(0, "ranking", perm_df.index + 1)
        tables["ml_importancia_permutacao.csv"] = perm_df

    pred_path = artifacts_dir / "test_predictions.csv"
    if pred_path.is_file():
        raw_pred = pd.read_csv(pred_path)
        real = pd.to_numeric(raw_pred["Real"], errors="coerce")
        prev = pd.to_numeric(raw_pred["Previsto"], errors="coerce")
        resid = pd.to_numeric(raw_pred["Residual"], errors="coerce")
        erro_abs = resid.abs()
        erro_pct = np.where(real > 0, (erro_abs / real) * 100.0, np.nan)
        lim_inf = prev - band_radius if np.isfinite(band_radius) else np.nan
        lim_sup = prev + band_radius if np.isfinite(band_radius) else np.nan
        dentro_faixa = (
            (real >= lim_inf) & (real <= lim_sup)
            if np.isfinite(band_radius)
            else pd.Series([None] * len(raw_pred))
        )

        tables["ml_previsoes_teste.csv"] = pd.DataFrame(
            {
                "indice_registro": raw_pred["index"],
                "valor_real": real,
                "valor_previsto": prev,
                "residuo": resid,
                "erro_absoluto": erro_abs,
                "erro_percentual": np.round(erro_pct, 2),
                "limite_inferior_q90": lim_inf,
                "limite_superior_q90": lim_sup,
                "dentro_faixa_q90": dentro_faixa,
            }
        )

    out_path = artifacts_dir / "outlier_sensitivity.csv"
    if out_path.is_file():
        out_df = pd.read_csv(out_path).rename(
            columns={
                "Fold": "fold",
                "Removidos no treino": "removidos_no_treino",
                "RMSE todos - validacao completa": "rmse_todos_validacao_completa",
                "RMSE filtrado - validacao completa": "rmse_filtrado_validacao_completa",
                "RMSE todos - validacao sem extremos": "rmse_todos_validacao_sem_extremos",
                "RMSE filtrado - validacao sem extremos": "rmse_filtrado_validacao_sem_extremos",
            }
        )
        tables["ml_sensibilidade_outliers.csv"] = out_df

    return tables


def export_ml_artifacts(output_dir: Path, artifacts_dir: Path | None = None) -> list[str]:
    """Exporta as tabelas de desempenho de ML a partir de artifacts/."""
    tables = build_ml_tables(artifacts_dir or settings.artifacts_dir)
    exported: list[str] = []
    for filename, frame in tables.items():
        frame.to_csv(output_dir / filename, index=False, encoding="utf-8")
        exported.append(filename)
    return exported


def _find_local_raw_csv() -> Path | None:
    if not settings.raw_data_dir.is_dir():
        return None
    candidates = sorted(settings.raw_data_dir.glob("*.csv"))
    return candidates[0] if len(candidates) == 1 else None


def run_export(
    *,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    source: str = "auto",
    csv_path: Path | None = None,
    ml_only: bool = False,
) -> dict[str, Any]:
    """Executa a exportacao dos CSVs consumidos pelo projeto Power BI."""
    output_dir.mkdir(parents=True, exist_ok=True)
    exported_market: list[str] = []
    market_source_used = "none"

    if not ml_only:
        if source == "postgres":
            exported_market = export_market_from_postgres(output_dir)
            market_source_used = "postgres"
        elif source == "csv":
            resolved = csv_path or _find_local_raw_csv()
            if resolved is None or not resolved.is_file():
                raise FileNotFoundError(
                    "Informe --csv CAMINHO ou coloque um unico CSV em data/raw/."
                )
            exported_market = export_market_from_csv(output_dir, resolved)
            market_source_used = f"csv:{resolved}"
        elif source == "auto":
            try:
                exported_market = export_market_from_postgres(output_dir)
                market_source_used = "postgres"
            except Exception as pg_exc:
                resolved = csv_path or _find_local_raw_csv()
                if resolved is not None and resolved.is_file():
                    exported_market = export_market_from_csv(output_dir, resolved)
                    market_source_used = f"csv:{resolved}"
                else:
                    raise RuntimeError(
                        "Nao foi possivel conectar ao PostgreSQL nem localizar CSV local "
                        "em data/raw/. Use --csv CAMINHO ou --ml-only."
                    ) from pg_exc
        else:
            raise ValueError(f"Fonte invalida: {source}. Use auto, postgres ou csv.")

    exported_ml = export_ml_artifacts(output_dir)
    return {
        "output_dir": str(output_dir),
        "market_source": market_source_used,
        "market_files": exported_market,
        "ml_files": exported_ml,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Exporta tabelas estrela de mercado e artefatos de ML para CSVs do Power BI."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Diretorio de destino dos CSVs (padrao: data/powerbi).",
    )
    parser.add_argument(
        "--source",
        choices=("auto", "postgres", "csv"),
        default="auto",
        help="Origem das tabelas de mercado (padrao: auto).",
    )
    parser.add_argument(
        "--csv",
        dest="csv_path",
        type=Path,
        default=None,
        help="Caminho de um CSV bruto local do Ames Housing.",
    )
    parser.add_argument(
        "--ml-only",
        action="store_true",
        help="Exporta apenas as tabelas derivadas de artifacts/ (nao requer banco nem CSV bruto).",
    )
    args = parser.parse_args()
    result = run_export(
        output_dir=args.output_dir,
        source=args.source,
        csv_path=args.csv_path,
        ml_only=args.ml_only,
    )
    print("Exportacao Power BI concluida:")
    print(f"- output_dir: {result['output_dir']}")
    print(f"- market_source: {result['market_source']}")
    print(f"- market_files ({len(result['market_files'])}): {', '.join(result['market_files'])}")
    print(f"- ml_files ({len(result['ml_files'])}): {', '.join(result['ml_files'])}")


if __name__ == "__main__":
    main()
