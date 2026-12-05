from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine

from src.config import settings

LOCATION_COLUMNS = {
    "zoneamento": "MS Zoning",
    "tipo_rua": "Street",
    "tipo_beco": "Alley",
    "formato_lote": "Lot Shape",
    "contorno_terreno": "Land Contour",
    "servicos_disponiveis": "Utilities",
    "configuracao_lote": "Lot Config",
    "inclinacao_lote": "Land Slope",
    "condicao_proximidade_1": "Condition 1",
    "condicao_proximidade_2": "Condition 2",
}

PROPERTY_COLUMNS = {
    "classe_imovel": "MS SubClass",
    "frente_lote_ft": "Lot Frontage",
    "area_lote_sqft": "Lot Area",
    "tipo_edificacao": "Bldg Type",
    "estilo_casa": "House Style",
}

QUALITY_COLUMNS = {
    "qualidade_geral": "Overall Qual",
    "condicao_geral": "Overall Cond",
    "ano_construcao": "Year Built",
    "ano_reforma": "Year Remod/Add",
    "estilo_telhado": "Roof Style",
    "material_telhado": "Roof Matl",
    "exterior_1": "Exterior 1st",
    "exterior_2": "Exterior 2nd",
    "tipo_revestimento_pedra": "Mas Vnr Type",
    "area_revestimento_pedra": "Mas Vnr Area",
    "qualidade_exterior": "Exter Qual",
    "condicao_exterior": "Exter Cond",
    "tipo_fundacao": "Foundation",
    "qualidade_porao": "Bsmt Qual",
    "condicao_porao": "Bsmt Cond",
    "exposicao_porao": "Bsmt Exposure",
    "tipo_acabamento_porao_1": "BsmtFin Type 1",
    "area_acabada_porao_1": "BsmtFin SF 1",
    "tipo_acabamento_porao_2": "BsmtFin Type 2",
    "area_acabada_porao_2": "BsmtFin SF 2",
    "area_porao_nao_acabada": "Bsmt Unf SF",
    "area_total_porao": "Total Bsmt SF",
    "tipo_aquecimento": "Heating",
    "qualidade_aquecimento": "Heating QC",
    "ar_central": "Central Air",
    "sistema_eletrico": "Electrical",
    "area_primeiro_piso": "1st Flr SF",
    "area_segundo_piso": "2nd Flr SF",
    "area_acabamento_baixa_qualidade": "Low Qual Fin SF",
    "area_utilizada_acima_solo": "Gr Liv Area",
    "banheiros_completos_porao": "Bsmt Full Bath",
    "banheiros_meio_porao": "Bsmt Half Bath",
    "banheiros_completos_acima_solo": "Full Bath",
    "banheiros_meio_acima_solo": "Half Bath",
    "quartos_acima_solo": "Bedroom AbvGr",
    "cozinhas_acima_solo": "Kitchen AbvGr",
    "qualidade_cozinha": "Kitchen Qual",
    "total_comodos_acima_solo": "TotRms AbvGrd",
    "funcionalidade": "Functional",
    "quantidade_lareiras": "Fireplaces",
    "qualidade_lareira": "Fireplace Qu",
    "tipo_garagem": "Garage Type",
    "ano_garagem": "Garage Yr Blt",
    "acabamento_garagem": "Garage Finish",
    "capacidade_garagem_carros": "Garage Cars",
    "area_garagem_sqft": "Garage Area",
    "qualidade_garagem": "Garage Qual",
    "condicao_garagem": "Garage Cond",
    "entrada_pavimentada": "Paved Drive",
    "area_deck_madeira": "Wood Deck SF",
    "area_varanda_aberta": "Open Porch SF",
    "area_varanda_fechada": "Enclosed Porch",
    "area_varanda_tres_estacoes": "3Ssn Porch",
    "area_varanda_tela": "Screen Porch",
    "area_piscina": "Pool Area",
    "qualidade_piscina": "Pool QC",
    "tipo_cerca": "Fence",
    "caracteristica_extra": "Misc Feature",
    "valor_caracteristica_extra": "Misc Val",
}

INTEGER_COLUMNS = {
    "classe_imovel", "area_lote_sqft", "qualidade_geral", "condicao_geral", "ano_construcao", "ano_reforma",
    "area_acabada_porao_1", "area_acabada_porao_2", "area_porao_nao_acabada",
    "area_total_porao", "area_primeiro_piso", "area_segundo_piso",
    "area_acabamento_baixa_qualidade", "area_utilizada_acima_solo",
    "banheiros_completos_porao", "banheiros_meio_porao",
    "banheiros_completos_acima_solo", "banheiros_meio_acima_solo",
    "quartos_acima_solo", "cozinhas_acima_solo", "total_comodos_acima_solo",
    "quantidade_lareiras", "ano_garagem", "capacidade_garagem_carros",
    "area_garagem_sqft", "area_deck_madeira", "area_varanda_aberta",
    "area_varanda_fechada", "area_varanda_tres_estacoes", "area_varanda_tela",
    "area_piscina", "valor_caracteristica_extra",
}
FLOAT_COLUMNS = {"frente_lote_ft", "area_revestimento_pedra"}

def download_dataset(dataset_handle: str | None = None) -> Path:
    """Baixa o dataset com kagglehub e retorna seu diretorio local."""
    handle = dataset_handle or settings.dataset_handle
    try:
        import kagglehub
    except ImportError as exc:
        raise RuntimeError(
            "kagglehub nao esta instalado. Execute pip install -r requirements.txt "
            "ou informe um caminho CSV local com --csv."
        ) from exc
    path = Path(kagglehub.dataset_download(handle))
    if not path.exists():
        raise FileNotFoundError(f"Diretorio do dataset nao encontrado: {path}")
    return path

def locate_csv(dataset_path: Path, csv_filename: str | None = None) -> Path:
    csv_files = sorted(dataset_path.rglob("*.csv"))
    if not csv_files:
        raise FileNotFoundError("Nenhum arquivo CSV foi encontrado no dataset.")

    if csv_filename:
        matches = [item for item in csv_files if item.name == csv_filename]
        if not matches:
            raise FileNotFoundError(
                f"O arquivo '{csv_filename}' nao foi encontrado. "
                f"Arquivos disponiveis: {[item.name for item in csv_files]}"
            )
        return matches[0]

    if len(csv_files) != 1:
        raise ValueError(
            "Foram encontrados varios CSVs. Defina CSV_FILENAME. "
            f"Arquivos: {[item.name for item in csv_files]}"
        )
    return csv_files[0]

def load_raw_dataset(
    csv_path: str | Path | None = None,
    *,
    dataset_handle: str | None = None,
    csv_filename: str | None = None,
) -> tuple[pd.DataFrame, Path]:
    """Carrega CSV local ou baixa o dataset do Kaggle quando csv_path e omitido."""
    if csv_path is not None:
        path = Path(csv_path).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"CSV nao encontrado: {path}")
    else:
        dataset_dir = download_dataset(dataset_handle)
        path = locate_csv(dataset_dir, csv_filename or settings.csv_filename)

    df = pd.read_csv(path)
    if df.empty:
        raise ValueError(f"O CSV esta vazio: {path}")
    if settings.target not in df.columns:
        raise ValueError(
            f"Alvo '{settings.target}' nao encontrado no CSV. "
            f"Colunas: {df.columns.tolist()}"
        )
    return df, path

def _get_value(row: Mapping[str, Any] | pd.Series, source_column: str) -> Any:
    if source_column not in row:
        return None
    value = row[source_column]
    if pd.isna(value):
        return None
    if isinstance(value, np.generic):
        value = value.item()
    return value

def _number(value: Any, *, integer: bool = False) -> int | float | None:
    if value is None or pd.isna(value):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(number):
        return None
    return int(number) if integer else number

def _text(value: Any) -> str | None:
    if value is None or pd.isna(value):
        return None
    result = str(value).strip()
    return result if result else None

def _boolean(value: Any) -> bool | None:
    value = _text(value)
    if value is None:
        return None
    normalized = value.lower()
    if normalized in {"y", "yes", "true", "1"}:
        return True
    if normalized in {"n", "no", "false", "0"}:
        return False
    return None

def _source_property_id(df: pd.DataFrame) -> pd.Series:
    """Retorna uma coluna de identificadores unicos para cada imovel."""

    for candidate in ("Order", "Id"):
        if candidate in df.columns:
            ids = pd.to_numeric(df[candidate], errors="coerce")
            if ids.isna().any() or ids.duplicated().any():
                raise ValueError(
                    f"A coluna identificadora '{candidate}' possui valores ausentes "
                    "ou duplicados; nao e seguro usa-la como PK."
                )
            return ids.astype("int64")
    return pd.Series(np.arange(1, len(df) + 1), index=df.index, dtype="int64")

def _mapped_values(row: Mapping[str, Any] | pd.Series, mapping: dict[str, str]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for target_column, source_column in mapping.items():
        value = _get_value(row, source_column)
        if target_column == "ar_central":
            result[target_column] = _boolean(value)
        elif target_column in INTEGER_COLUMNS:
            result[target_column] = _number(value, integer=True)
        elif target_column in FLOAT_COLUMNS:
            result[target_column] = _number(value)
        else:
            result[target_column] = _text(value)
    return result

def apply_sql_file(engine: Engine, path: str | Path) -> None:
    """Executa um script SQL PostgreSQL dividido em comandos por ponto e virgula."""
    sql_text = Path(path).read_text(encoding="utf-8")
    statements = [part.strip() for part in sql_text.split(";") if part.strip()]
    with engine.begin() as connection:
        for statement in statements:
            result = connection.exec_driver_sql(statement)
            if result.returns_rows:
                result.fetchall()
            result.close()

def load_into_database(
    df: pd.DataFrame,
    engine: Engine,
    *,
    replace_existing: bool = False,
) -> int:
    """Carrega o DataFrame no banco de dados PostgreSQL, criando registros em varias tabelas."""

    required = {settings.target, "Neighborhood"}
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"Colunas obrigatorias para o ETL ausentes: {missing}")

    source = df.copy()
    source[settings.target] = pd.to_numeric(source[settings.target], errors="coerce")
    source = source.dropna(subset=[settings.target])
    source = source.loc[source[settings.target] > 0].copy()
    
    if source.empty:
        raise ValueError("Nao ha vendas validas para carregar no banco.")

    source["_imovel_id"] = _source_property_id(source)
    neighborhoods = sorted(
        {
            _text(value) or "Unknown"
            for value in source["Neighborhood"].tolist()
        }
    )

    with engine.begin() as connection:
        if replace_existing:
            connection.exec_driver_sql(
                "TRUNCATE TABLE vendas, qualidade_estrutura, imoveis, "
                "localizacao, bairros RESTART IDENTITY CASCADE"
            )

        connection.execute(
            text(
                "INSERT INTO bairros (nome_bairro) VALUES (:nome_bairro) "
                "ON CONFLICT (nome_bairro) DO NOTHING"
            ),
            [{"nome_bairro": name} for name in neighborhoods],
        )
        bairro_lookup = {
            name: bairro_id
            for bairro_id, name in connection.execute(
                text("SELECT bairro_id, nome_bairro FROM bairros")
            ).all()
        }

        rows = build_insert_rows(source, bairro_lookup)

        _insert_in_batches(connection, "localizacao", LOCATION_TABLE_COLUMNS,
                           rows["localizacao"], "localizacao_id")
        _insert_in_batches(connection, "imoveis", PROPERTY_TABLE_COLUMNS,
                           rows["imoveis"], "imovel_id")
        _insert_in_batches(connection, "qualidade_estrutura", QUALITY_TABLE_COLUMNS,
                           rows["qualidade_estrutura"], "imovel_id")
        _insert_in_batches(connection, "vendas", SALE_TABLE_COLUMNS,
                           rows["vendas"], "imovel_id")

        connection.execute(
            text(
                "SELECT setval(pg_get_serial_sequence('localizacao', 'localizacao_id'), "
                "COALESCE((SELECT MAX(localizacao_id) FROM localizacao), 1), "
                "(SELECT COUNT(*) > 0 FROM localizacao))"
            )
        )

    return len(source)

def run_etl(
    csv_path: str | Path | None = None,
    *,
    replace_existing: bool = False,
    apply_analytics: bool = True,
) -> dict[str, Any]:
    raw_df, resolved_path = load_raw_dataset(csv_path)
    engine = create_engine(settings.database_url, pool_pre_ping=True)
    try:
        schema_path = settings.sql_dir / "schema.sql"
        if not schema_path.exists():
            raise FileNotFoundError(f"schema.sql nao encontrado: {schema_path}")
        apply_sql_file(engine, schema_path)
        rows_loaded = load_into_database(
            raw_df, engine, replace_existing=replace_existing
        )

        if apply_analytics:
            analytics_path = settings.sql_dir / "analytics.sql"
            if not analytics_path.exists():
                raise FileNotFoundError(
                    f"analytics.sql nao encontrado: {analytics_path}"
                )
            apply_sql_file(engine, analytics_path)

        return {
            "csv_path": str(resolved_path),
            "source_rows": int(len(raw_df)),
            "loaded_rows": int(rows_loaded),
            "database_url": settings.database_url.split("@")[ -1],
        }
    finally:
        engine.dispose()

BATCH_SIZE = 1000

LOCATION_TABLE_COLUMNS = ["localizacao_id", "bairro_id", *LOCATION_COLUMNS]
PROPERTY_TABLE_COLUMNS = ["imovel_id", "localizacao_id", *PROPERTY_COLUMNS]
QUALITY_TABLE_COLUMNS = ["imovel_id", *QUALITY_COLUMNS]
SALE_TABLE_COLUMNS = [
    "imovel_id", "mes_venda", "ano_venda",
    "tipo_venda", "condicao_venda", "preco_venda",
]

def build_insert_rows(
    source: pd.DataFrame, bairro_lookup: dict[str, int]
) -> dict[str, list[dict[str, Any]]]:
    """Monta, em memória, as linhas de cada tabela (sem tocar no banco)."""
    rows: dict[str, list[dict[str, Any]]] = {
        "localizacao": [], "imoveis": [], "qualidade_estrutura": [], "vendas": [],
    }
    for record in source.to_dict("records"):
        property_id = int(record["_imovel_id"])
        neighborhood = _text(_get_value(record, "Neighborhood")) or "Unknown"

        location = _mapped_values(record, LOCATION_COLUMNS)
        location.update(
            {"localizacao_id": property_id, "bairro_id": bairro_lookup[neighborhood]}
        )
        rows["localizacao"].append(location)

        prop = _mapped_values(record, PROPERTY_COLUMNS)
        prop.update({"imovel_id": property_id, "localizacao_id": property_id})
        rows["imoveis"].append(prop)

        quality = _mapped_values(record, QUALITY_COLUMNS)
        quality["imovel_id"] = property_id
        rows["qualidade_estrutura"].append(quality)

        rows["vendas"].append(
            {
                "imovel_id": property_id,
                "mes_venda": _number(_get_value(record, "Mo Sold"), integer=True),
                "ano_venda": _number(_get_value(record, "Yr Sold"), integer=True),
                "tipo_venda": _text(_get_value(record, "Sale Type")),
                "condicao_venda": _text(_get_value(record, "Sale Condition")),
                "preco_venda": _number(_get_value(record, settings.target)),
            }
        )
    return rows

def _insert_in_batches(
    connection,
    table: str,
    columns: list[str],
    rows: list[dict[str, Any]],
    conflict_column: str,
) -> None:
    statement = text(
        f"INSERT INTO {table} ({', '.join(columns)}) "
        f"VALUES ({', '.join(f':{column}' for column in columns)}) "
        f"ON CONFLICT ({conflict_column}) DO NOTHING"
    )
    for start in range(0, len(rows), BATCH_SIZE):
        connection.execute(statement, rows[start : start + BATCH_SIZE])

def main() -> None:
    parser = argparse.ArgumentParser(description="ETL do Ames Housing para PostgreSQL")
    parser.add_argument("--csv", dest="csv_path", help="Caminho de um CSV local")
    parser.add_argument(
        "--replace",
        action="store_true",
        help="Apaga e recarrega os dados existentes (TRUNCATE).",
    )
    parser.add_argument(
        "--skip-analytics",
        action="store_true",
        help="Nao executa sql/analytics.sql apos a carga.",
    )
    args = parser.parse_args()
    result = run_etl(
        args.csv_path,
        replace_existing=args.replace,
        apply_analytics=not args.skip_analytics,
    )
    print("ETL concluido:")
    for key, value in result.items():
        print(f"- {key}: {value}")


if __name__ == "__main__":
    main()
