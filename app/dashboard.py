from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.express as px
import streamlit as st
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import settings
from src.predict import AmesHousingPredictor

st.set_page_config(
    page_title="Ames Housing | Analytics & ML",
    page_icon="🏡",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
      .block-container { padding-top: 1.7rem; padding-bottom: 2.5rem; }
      [data-testid="stMetric"] {
        background: rgba(128, 128, 128, 0.055);
        border: 1px solid rgba(128, 128, 128, 0.17);
        padding: 0.85rem 1rem;
        border-radius: 0.75rem;
      }
      .dashboard-subtitle { color: #8b929e; margin-top: -0.55rem; }
      .section-note { color: #8b929e; font-size: 0.88rem; }
      div[data-testid="stForm"] {
        border: 1px solid rgba(128, 128, 128, 0.22);
        border-radius: 0.8rem;
        padding: 1rem;
      }
    </style>
    """,
    unsafe_allow_html=True,
)

CURRENCY = "$"
PLOT_TEMPLATE = "plotly_white"
ENGINEERED_FEATURES = {"Idade_da_Casa", "Anos_desde_Reforma"}

CATEGORY_SOURCE_QUERIES: dict[str, str] = {
    "Neighborhood": "SELECT DISTINCT nome_bairro AS value FROM bairros WHERE nome_bairro IS NOT NULL ORDER BY nome_bairro",
    "MS Zoning": "SELECT DISTINCT zoneamento AS value FROM localizacao WHERE zoneamento IS NOT NULL ORDER BY zoneamento",
    "Street": "SELECT DISTINCT tipo_rua AS value FROM localizacao WHERE tipo_rua IS NOT NULL ORDER BY tipo_rua",
    "Alley": "SELECT DISTINCT tipo_beco AS value FROM localizacao WHERE tipo_beco IS NOT NULL ORDER BY tipo_beco",
    "Lot Shape": "SELECT DISTINCT formato_lote AS value FROM localizacao WHERE formato_lote IS NOT NULL ORDER BY formato_lote",
    "Land Contour": "SELECT DISTINCT contorno_terreno AS value FROM localizacao WHERE contorno_terreno IS NOT NULL ORDER BY contorno_terreno",
    "Lot Config": "SELECT DISTINCT configuracao_lote AS value FROM localizacao WHERE configuracao_lote IS NOT NULL ORDER BY configuracao_lote",
    "Land Slope": "SELECT DISTINCT inclinacao_lote AS value FROM localizacao WHERE inclinacao_lote IS NOT NULL ORDER BY inclinacao_lote",
    "Condition 1": "SELECT DISTINCT condicao_proximidade_1 AS value FROM localizacao WHERE condicao_proximidade_1 IS NOT NULL ORDER BY condicao_proximidade_1",
    "Condition 2": "SELECT DISTINCT condicao_proximidade_2 AS value FROM localizacao WHERE condicao_proximidade_2 IS NOT NULL ORDER BY condicao_proximidade_2",
    "Bldg Type": "SELECT DISTINCT tipo_edificacao AS value FROM imoveis WHERE tipo_edificacao IS NOT NULL ORDER BY tipo_edificacao",
    "House Style": "SELECT DISTINCT estilo_casa AS value FROM imoveis WHERE estilo_casa IS NOT NULL ORDER BY estilo_casa",
}

BASIC_FIELDS: dict[str, list[str]] = {
    "Localização e terreno": [
        "Neighborhood",
        "MS Zoning",
        "MS SubClass",
        "Lot Frontage",
        "Lot Area",
    ],
    "Qualidade e dimensões": [
        "Overall Qual",
        "Overall Cond",
        "Year Built",
        "Year Remod/Add",
        "Gr Liv Area",
        "Total Bsmt SF",
        "1st Flr SF",
        "2nd Flr SF",
    ],
    "Cômodos e garagem": [
        "Full Bath",
        "Half Bath",
        "Bedroom AbvGr",
        "Kitchen Qual",
        "Garage Type",
        "Garage Cars",
        "Garage Area",
        "Central Air",
    ],
    "Venda": ["Mo Sold", "Yr Sold", "Sale Type", "Sale Condition"],
}

INTEGER_FEATURES = {
    "MS SubClass",
    "Lot Area",
    "Overall Qual",
    "Overall Cond",
    "Year Built",
    "Year Remod/Add",
    "Gr Liv Area",
    "Total Bsmt SF",
    "1st Flr SF",
    "2nd Flr SF",
    "Full Bath",
    "Half Bath",
    "Bedroom AbvGr",
    "Garage Cars",
    "Garage Area",
    "Mo Sold",
    "Yr Sold",
}

FRIENDLY_LABELS = {
    "MS SubClass": "Classe do imóvel (MS SubClass)",
    "Lot Frontage": "Frente do lote (ft)",
    "Lot Area": "Área do lote (sq ft)",
    "Overall Qual": "Qualidade geral (1–10)",
    "Overall Cond": "Condição geral (1–10)",
    "Year Built": "Ano de construção",
    "Year Remod/Add": "Ano da reforma",
    "Gr Liv Area": "Área habitável acima do solo (sq ft)",
    "Total Bsmt SF": "Área total do porão (sq ft)",
    "1st Flr SF": "Área do primeiro piso (sq ft)",
    "2nd Flr SF": "Área do segundo piso (sq ft)",
    "Full Bath": "Banheiros completos acima do solo",
    "Half Bath": "Meios-banheiros acima do solo",
    "Bedroom AbvGr": "Quartos acima do solo",
    "Garage Cars": "Capacidade da garagem (carros)",
    "Garage Area": "Área da garagem (sq ft)",
    "Mo Sold": "Mês da venda",
    "Yr Sold": "Ano da venda",
}

@st.cache_resource(show_spinner=False)
def get_engine() -> Engine:
    """Cria uma conexão reutilizável com o PostgreSQL configurado no projeto."""
    return create_engine(settings.database_url, pool_pre_ping=True)

@st.cache_resource(show_spinner=False)
def get_predictor() -> AmesHousingPredictor:
    """Carrega o preditor uma vez por sessão/processo Streamlit."""
    return AmesHousingPredictor(artifacts_dir=settings.artifacts_dir)

@st.cache_data(ttl=300, show_spinner=False)
def read_query(sql: str) -> pd.DataFrame:
    """Executa consultas internas fixas e mantém o resultado em cache por 5 min."""
    with get_engine().connect() as connection:
        return pd.read_sql_query(text(sql), connection)

@st.cache_data(ttl=3600, show_spinner=False)
def get_category_options(feature_name: str) -> list[str]:
    """Busca categorias nas tabelas relacionais usando consultas permitidas."""
    sql = CATEGORY_SOURCE_QUERIES.get(feature_name)
    if sql is None:
        return []
    try:
        frame = read_query(sql)
        if frame.empty:
            return []
        return [str(value) for value in frame["value"].dropna().tolist()]
    except Exception:
        return []

@st.cache_data(ttl=300, show_spinner=False)
def read_artifact_csv(filename: str) -> pd.DataFrame:
    """Lê CSVs conhecidos do diretório de artefatos."""
    allowed = {
        "cross_validation_results.csv",
        "permutation_importance.csv",
        "test_predictions.csv",
        "outlier_sensitivity.csv",
    }
    if filename not in allowed:
        raise ValueError("Artefato CSV não permitido.")
    path = Path(settings.artifacts_dir) / filename
    if not path.is_file():
        return pd.DataFrame()
    return pd.read_csv(path)

def read_metrics() -> dict[str, Any]:
    path = Path(settings.artifacts_dir) / "metrics.json"
    if not path.is_file():
        raise FileNotFoundError(f"Arquivo de métricas não encontrado: {path}")
    return json.loads(path.read_text(encoding="utf-8"))

def read_metadata() -> dict[str, Any]:
    path = Path(settings.artifacts_dir) / "metadata.json"
    if not path.is_file():
        raise FileNotFoundError(f"Arquivo de metadados não encontrado: {path}")
    return json.loads(path.read_text(encoding="utf-8"))

def format_money(value: Any, decimals: int = 0) -> str:
    if value is None or pd.isna(value):
        return "—"
    return f"{CURRENCY}{float(value):,.{decimals}f}"

def format_number(value: Any, decimals: int = 1) -> str:
    if value is None or pd.isna(value):
        return "—"
    return f"{float(value):,.{decimals}f}"

def normalize_column_name(name: str) -> str:
    return "".join(character.lower() for character in str(name) if character.isalnum())

def find_column(frame: pd.DataFrame, candidates: list[str]) -> str | None:
    """Localiza uma coluna sem depender de maiúsculas, espaços ou underscores."""
    lookup = {normalize_column_name(column): column for column in frame.columns}
    for candidate in candidates:
        found = lookup.get(normalize_column_name(candidate))
        if found is not None:
            return found
    return None

def show_database_warning(error: Exception) -> None:
    st.warning(
        "Não foi possível consultar o PostgreSQL. Confirme a conexão definida "
        "em `.env` e se `sql/analytics.sql` já foi executado."
    )
    with st.expander("Detalhes técnicos"):
        st.code(str(error))

def show_page_header(title: str, subtitle: str) -> None:
    st.title(title)
    st.markdown(f'<p class="dashboard-subtitle">{subtitle}</p>', unsafe_allow_html=True)

def page_overview() -> None:
    show_page_header(
        "Visão geral do mercado",
        "Indicadores de vendas e características dos imóveis de Ames, Iowa.",
    )

    try:
        kpis = read_query("SELECT * FROM vw_kpis_gerais").iloc[0]
        ranking = read_query(
            "SELECT * FROM vw_ranking_bairros ORDER BY ranking_preco_medio"
        )
        monthly = read_query(
            "SELECT * FROM vw_evolucao_vendas ORDER BY ano_venda, mes_venda"
        )
        quality = read_query(
            "SELECT * FROM vw_preco_por_qualidade ORDER BY qualidade_geral"
        )
    except Exception as error:
        show_database_warning(error)
        return

    metric_columns = st.columns(4)
    metric_columns[0].metric("Vendas", format_number(kpis["total_vendas"], 0))
    metric_columns[1].metric("Preço médio", format_money(kpis["preco_medio"]))
    metric_columns[2].metric("Preço mediano", format_money(kpis["preco_mediano"]))
    metric_columns[3].metric(
        "Preço médio por sq ft", format_money(kpis["preco_medio_por_sqft"], 2)
    )

    second_metrics = st.columns(3)
    second_metrics[0].metric(
        "Qualidade média", format_number(kpis["qualidade_media"], 2)
    )
    second_metrics[1].metric(
        "Imóveis reformados", format_number(kpis["total_imoveis_reformados"], 0)
    )
    second_metrics[2].metric(
        "Reformados",
        f'{format_number(kpis["percentual_reformados"], 1)}%',
    )

    st.divider()
    left, right = st.columns([1.15, 0.85], gap="large")

    with left:
        st.subheader("Bairros por preço médio")
        if ranking.empty:
            st.info("A View `vw_ranking_bairros` não retornou dados.")
        else:
            top_n = st.slider(
                "Quantidade de bairros",
                min_value=5,
                max_value=min(28, max(5, len(ranking))),
                value=min(10, len(ranking)),
                key="overview_top_neighborhoods",
            )
            top = ranking.sort_values("preco_medio", ascending=False).head(top_n)
            chart = px.bar(
                top.sort_values("preco_medio"),
                x="preco_medio",
                y="bairro",
                orientation="h",
                text_auto=".2s",
                labels={"preco_medio": "Preço médio (US$)", "bairro": "Bairro"},
                template=PLOT_TEMPLATE,
            )
            chart.update_layout(height=430, yaxis_title=None, xaxis_title="Preço médio (US$)")
            st.plotly_chart(chart, use_container_width=True)

    with right:
        st.subheader("Preço médio por qualidade")
        if quality.empty:
            st.info("A View `vw_preco_por_qualidade` não retornou dados.")
        else:
            chart = px.bar(
                quality,
                x="qualidade_geral",
                y="preco_medio",
                color="qualidade_geral",
                labels={
                    "qualidade_geral": "Qualidade geral",
                    "preco_medio": "Preço médio (US$)",
                },
                template=PLOT_TEMPLATE,
            )
            chart.update_layout(height=430, showlegend=False, xaxis_title="Qualidade geral")
            st.plotly_chart(chart, use_container_width=True)

    st.divider()
    st.subheader("Evolução das vendas")
    if monthly.empty:
        st.info("A View `vw_evolucao_vendas` não retornou dados.")
    else:
        monthly = monthly.copy()
        monthly["periodo"] = pd.to_datetime(
            monthly["ano_venda"].astype(int).astype(str)
            + "-"
            + monthly["mes_venda"].astype(int).astype(str).str.zfill(2)
            + "-01"
        )
        chart = px.line(
            monthly,
            x="periodo",
            y="preco_medio",
            markers=True,
            hover_data=["quantidade_vendas", "volume_financeiro"],
            labels={"periodo": "Mês", "preco_medio": "Preço médio (US$)"},
            template=PLOT_TEMPLATE,
        )
        chart.update_layout(height=370, xaxis_title=None, yaxis_title="Preço médio (US$)")
        st.plotly_chart(chart, use_container_width=True)

    with st.expander("Consultar ranking completo de bairros"):
        display = ranking.copy()
        for column in ["preco_medio", "preco_mediano", "preco_medio_por_sqft"]:
            if column in display.columns:
                display[column] = display[column].map(lambda value: format_money(value, 2))
        st.dataframe(display, use_container_width=True, hide_index=True)
        st.download_button(
            "Baixar ranking em CSV",
            ranking.to_csv(index=False).encode("utf-8-sig"),
            file_name="ranking_bairros_ames_housing.csv",
            mime="text/csv",
        )


# Página 2 — Estimativa de preço

def render_feature_input(
    feature: str,
    *,
    defaults: dict[str, Any],
    numeric_features: set[str],
    key_prefix: str,
) -> Any:
    """Renderiza um controle tipado para uma feature do contrato do modelo."""
    label = FRIENDLY_LABELS.get(feature, feature)
    default = defaults.get(feature)

    if feature in numeric_features:
        if default is None or pd.isna(default):
            default = 0.0
        value = float(default)
        is_integer = feature in INTEGER_FEATURES
        return st.number_input(
            label,
            value=float(round(value)) if is_integer else value,
            step=1.0 if is_integer else 0.1,
            format="%.0f" if is_integer else "%.2f",
            key=f"{key_prefix}_{feature}",
            help=f"Nome original da variável no dataset: {feature}.",
        )

    default_text = "" if default is None else str(default)
    if feature in CATEGORY_SOURCE_QUERIES:
        options = get_category_options(feature)
        if default_text and default_text not in options:
            options = [default_text, *options]
        if options:
            selected_index = options.index(default_text) if default_text in options else 0
            return st.selectbox(
                label,
                options=options,
                index=selected_index,
                key=f"{key_prefix}_{feature}",
                help=f"Nome original da variável no dataset: {feature}.",
            )

    return st.text_input(
        label,
        value=default_text,
        key=f"{key_prefix}_{feature}",
        help=f"Categoria do dataset. Nome original: {feature}.",
    )

def page_prediction() -> None:
    show_page_header(
        "Estimativa de preço",
        "Simule o preço de venda de um imóvel usando o Gradient Boosting treinado.",
    )

    try:
        predictor = get_predictor()
        metadata = predictor.metadata
        defaults = predictor.get_feature_defaults()
    except Exception as error:
        st.error("Não foi possível carregar o modelo e seus metadados.")
        with st.expander("Detalhes técnicos"):
            st.code(str(error))
        return

    feature_names = list(predictor.feature_names)
    numeric_features = set(metadata.get("numeric_features", []))
    categorical_features = set(metadata.get("categorical_features", []))
    missing_defaults = [name for name in feature_names if name not in defaults]
    unsupported = [
        name
        for name in feature_names
        if name not in numeric_features
        and name not in categorical_features
    ]
    if missing_defaults or unsupported:
        st.error(
            "Os metadados não correspondem integralmente ao contrato do modelo. "
            f"Valores padrão ausentes: {missing_defaults}. "
            f"Features sem tipo: {unsupported}."
        )
        return

    st.info(
        "Preencha as características conhecidas do imóvel. As demais variáveis "
        "começam com as medianas (numéricas) ou modas (categóricas) calculadas "
        "no conjunto de treinamento; você pode alterá-las em **Recursos avançados**."
    )

    payload: dict[str, Any] = {}
    used_basic = {feature for fields in BASIC_FIELDS.values() for feature in fields}
    available_basic = {
        section: [feature for feature in fields if feature in feature_names]
        for section, fields in BASIC_FIELDS.items()
    }

    with st.form("property_prediction_form", clear_on_submit=False):
        st.subheader("Características principais")
        main_columns = st.columns(2, gap="large")
        for index, (section, fields) in enumerate(available_basic.items()):
            with main_columns[index % 2]:
                st.markdown(f"**{section}**")
                for feature in fields:
                    payload[feature] = render_feature_input(
                        feature,
                        defaults=defaults,
                        numeric_features=numeric_features,
                        key_prefix="basic",
                    )

        advanced_features = [
            feature
            for feature in feature_names
            if feature not in used_basic and feature not in ENGINEERED_FEATURES
        ]
        with st.expander(
            f"Recursos avançados ({len(advanced_features)} variáveis)",
            expanded=False,
        ):
            st.caption(
                "Esses campos são opcionais para uma simulação rápida, pois já "
                "recebem valores padrão. Ajuste-os quando tiver informações mais precisas."
            )
            advanced_columns = st.columns(3, gap="medium")
            for index, feature in enumerate(advanced_features):
                with advanced_columns[index % 3]:
                    payload[feature] = render_feature_input(
                        feature,
                        defaults=defaults,
                        numeric_features=numeric_features,
                        key_prefix="advanced",
                    )

        submitted = st.form_submit_button(
            "Estimar preço do imóvel",
            type="primary",
            use_container_width=True,
        )

    if not submitted:
        st.caption("A estimativa será exibida após o envio do formulário.")
        return

    if {"Yr Sold", "Year Built"}.issubset(payload):
        payload["Idade_da_Casa"] = float(payload["Yr Sold"]) - float(payload["Year Built"])
    if {"Yr Sold", "Year Remod/Add"}.issubset(payload):
        payload["Anos_desde_Reforma"] = (
            float(payload["Yr Sold"]) - float(payload["Year Remod/Add"])
        )

    try:
        result = predictor.predict_with_error_band(payload)[0]
    except Exception as error:
        st.error("Não foi possível gerar a estimativa. Revise os campos informados.")
        with st.expander("Detalhes técnicos"):
            st.code(str(error))
        return

    st.divider()
    st.subheader("Resultado da estimativa")
    result_columns = st.columns([1.2, 1, 1])
    result_columns[0].metric(
        "Preço estimado",
        format_money(result["prediction"], 2),
    )
    result_columns[1].metric(
        "Limite inferior empírico",
        format_money(result["lower_bound"], 2),
    )
    result_columns[2].metric(
        "Limite superior empírico",
        format_money(result["upper_bound"], 2),
    )
    st.warning(
        "A faixa apresentada é uma referência empírica construída a partir do "
        "percentil 90 dos erros absolutos do holdout. Não é intervalo de confiança "
        "estatístico nem garantia de que o erro desta previsão ficará dentro dela."
    )

    summary = pd.DataFrame(
        {
            "Indicador": [
                "Preço estimado",
                "Limite inferior empírico",
                "Limite superior empírico",
                "Raio da faixa empírica",
            ],
            "Valor (US$)": [
                result["prediction"],
                result["lower_bound"],
                result["upper_bound"],
                result["error_band_radius"],
            ],
        }
    )
    st.download_button(
        "Baixar resultado da estimativa (CSV)",
        summary.to_csv(index=False).encode("utf-8-sig"),
        file_name="estimativa_ames_housing.csv",
        mime="text/csv",
    )

    with st.expander("Ver os valores utilizados na previsão"):
        input_frame = pd.DataFrame([payload]).reindex(columns=feature_names)
        st.dataframe(input_frame, use_container_width=True, hide_index=True)


# Página 3 — Desempenho do modelo

def page_model_performance() -> None:
    show_page_header(
        "Desempenho do modelo",
        "Métricas de teste, comparação dos modelos e explicabilidade por permutação.",
    )

    try:
        metrics = read_metrics()
        metadata = read_metadata()
    except Exception as error:
        st.error("Não foi possível carregar os artefatos de avaliação.")
        with st.expander("Detalhes técnicos"):
            st.code(str(error))
        return

    test_metrics = metrics.get("test", {})
    baseline = metrics.get("baseline_test", {})
    st.markdown(
        f"**Modelo selecionado:** `{metrics.get('selected_model', 'Não informado')}`  "
        f" · **Target:** `{metadata.get('target', 'Não informado')}`"
    )

    metric_columns = st.columns(3)
    metric_columns[0].metric(
        "RMSE — teste",
        format_money(test_metrics.get("RMSE"), 2),
        delta=(
            f"{(1 - test_metrics['RMSE'] / baseline['RMSE']) * 100:.1f}% vs. baseline"
            if baseline.get("RMSE")
            else None
        ),
        delta_color="normal",
    )
    metric_columns[1].metric(
        "MAE — teste",
        format_money(test_metrics.get("MAE"), 2),
        delta=(
            f"{(1 - test_metrics['MAE'] / baseline['MAE']) * 100:.1f}% vs. baseline"
            if baseline.get("MAE")
            else None
        ),
        delta_color="normal",
    )
    metric_columns[2].metric(
        "R² — teste",
        format_number(test_metrics.get("R2"), 4),
        delta=(
            f"{(test_metrics['R2'] - baseline['R2']):+.4f} vs. baseline"
            if baseline.get("R2") is not None
            else None
        ),
        delta_color="normal",
    )

    secondary = st.columns(3)
    secondary[0].metric("RMSE — CV", format_money(metrics.get("cv_rmse"), 2))
    secondary[1].metric(
        "Erro absoluto — percentil 90",
        format_money(metrics.get("test_absolute_error_q90"), 2),
    )
    secondary[2].metric(
        "Amostras de teste",
        format_number(metadata.get("training", {}).get("test_rows"), 0),
    )

    st.caption(
        "As métricas de teste representam o holdout informado pelo treinamento. "
        "A comparação com o baseline é calculada a partir de metrics.json."
    )
    st.divider()

    cv = read_artifact_csv("cross_validation_results.csv")
    importance = read_artifact_csv("permutation_importance.csv")
    predictions = read_artifact_csv("test_predictions.csv")
    outliers = read_artifact_csv("outlier_sensitivity.csv")

    tab_cv, tab_importance, tab_predictions, tab_outliers = st.tabs(
        ["Comparação de modelos", "Importância das variáveis", "Previsões de teste", "Outliers"]
    )

    with tab_cv:
        st.subheader("Resultados da validação cruzada")
        if cv.empty:
            st.info("`cross_validation_results.csv` não foi encontrado ou está vazio.")
        else:
            rmse_column = find_column(
                cv,
                ["cv_rmse", "mean_test_score", "rmse", "rmse_mean", "score"],
            )
            model_column = find_column(
                cv,
                ["model", "modelo", "model_name", "name"],
            )
            if rmse_column and model_column:
                chart = px.bar(
                    cv,
                    x=model_column,
                    y=rmse_column,
                    color=model_column,
                    labels={model_column: "Modelo", rmse_column: "RMSE CV"},
                    template=PLOT_TEMPLATE,
                )
                chart.update_layout(showlegend=False, height=390)
                st.plotly_chart(chart, use_container_width=True)
            st.dataframe(cv, use_container_width=True, hide_index=True)
            st.download_button(
                "Baixar resultados da validação cruzada",
                cv.to_csv(index=False).encode("utf-8-sig"),
                file_name="cross_validation_results.csv",
                mime="text/csv",
                key="download_cv",
            )

    with tab_importance:
        st.subheader("Importância por permutação")
        if importance.empty:
            st.info("`permutation_importance.csv` não foi encontrado ou está vazio.")
        else:
            feature_column = find_column(
                importance,
                ["feature", "feature_name", "atributo", "variavel", "column"],
            )
            score_column = find_column(
                importance,
                [
                    "importance_mean",
                    "mean_importance",
                    "importance",
                    "mean",
                    "score",
                ],
            )
            if feature_column and score_column:
                top = importance.nlargest(15, score_column).sort_values(score_column)
                chart = px.bar(
                    top,
                    x=score_column,
                    y=feature_column,
                    orientation="h",
                    labels={
                        score_column: "Queda média na métrica após permutação",
                        feature_column: "Variável",
                    },
                    template=PLOT_TEMPLATE,
                )
                chart.update_layout(height=560, yaxis_title=None)
                st.plotly_chart(chart, use_container_width=True)
            else:
                st.info(
                    "Não reconheci automaticamente as colunas de variável e importância. "
                    "A tabela completa está disponível abaixo."
                )
            st.dataframe(importance, use_container_width=True, hide_index=True)
            st.download_button(
                "Baixar importância por permutação",
                importance.to_csv(index=False).encode("utf-8-sig"),
                file_name="permutation_importance.csv",
                mime="text/csv",
                key="download_importance",
            )

    with tab_predictions:
        st.subheader("Valores reais versus previstos")
        if predictions.empty:
            st.info("`test_predictions.csv` não foi encontrado ou está vazio.")
        else:
            actual_column = find_column(
                predictions,
                ["y_true", "actual", "real", "saleprice_real", "target", "observed"],
            )
            predicted_column = find_column(
                predictions,
                ["y_pred", "predicted", "previsto", "prediction", "saleprice_pred"],
            )
            if actual_column and predicted_column:
                chart = px.scatter(
                    predictions,
                    x=actual_column,
                    y=predicted_column,
                    opacity=0.65,
                    labels={
                        actual_column: "Preço real (US$)",
                        predicted_column: "Preço previsto (US$)",
                    },
                    template=PLOT_TEMPLATE,
                )
                minimum = min(
                    predictions[actual_column].min(),
                    predictions[predicted_column].min(),
                )
                maximum = max(
                    predictions[actual_column].max(),
                    predictions[predicted_column].max(),
                )
                chart.add_shape(
                    type="line",
                    x0=minimum,
                    y0=minimum,
                    x1=maximum,
                    y1=maximum,
                    line={"dash": "dash", "color": "gray"},
                )
                chart.update_layout(height=480)
                st.plotly_chart(chart, use_container_width=True)
            else:
                st.info(
                    "Não reconheci automaticamente as colunas de valores reais e previstos. "
                    "A tabela completa está disponível abaixo."
                )
            st.dataframe(predictions.head(100), use_container_width=True, hide_index=True)
            st.download_button(
                "Baixar previsões do conjunto de teste",
                predictions.to_csv(index=False).encode("utf-8-sig"),
                file_name="test_predictions.csv",
                mime="text/csv",
                key="download_predictions",
            )

    with tab_outliers:
        st.subheader("Sensibilidade a valores extremos")
        st.caption(
            "A análise registra o efeito da região de área habitável acima do limiar "
            "configurado. Ela não implica remoção automática desses imóveis."
        )
        if outliers.empty:
            st.info("`outlier_sensitivity.csv` não foi encontrado ou está vazio.")
        else:
            st.dataframe(outliers, use_container_width=True, hide_index=True)
            st.download_button(
                "Baixar análise de outliers",
                outliers.to_csv(index=False).encode("utf-8-sig"),
                file_name="outlier_sensitivity.csv",
                mime="text/csv",
                key="download_outliers",
            )

    with st.expander("Metadados do experimento"):
        training = metadata.get("training", {})
        st.json(
            {
                "created_at_utc": metadata.get("created_at_utc"),
                "dataset_handle": metadata.get("dataset_handle"),
                "target": metadata.get("target"),
                "selected_model": metadata.get("selected_model"),
                "training": training,
                "best_optuna_params": metadata.get("best_optuna_params", {}),
                "outlier_analysis": metadata.get("outlier_analysis", {}),
            }
        )

# Navegação principal

def main() -> None:
    with st.sidebar:
        st.markdown("# 🏡 Ames Housing")
        st.caption("Analytics · Machine Learning · PostgreSQL")
        page = st.radio(
            "Navegação",
            [
                "Visão geral",
                "Estimativa de preço",
                "Desempenho do modelo",
            ],
            label_visibility="collapsed",
        )
        st.divider()
        st.markdown("**Sobre o projeto**")
        st.caption(
            "Pipeline de dados e modelo de regressão para estimativa dos preços "
            "de imóveis do Ames Housing Dataset."
        )
        st.caption("Valores monetários apresentados em dólares americanos (US$).")
        if st.button("Atualizar dados do dashboard", use_container_width=True):
            st.cache_data.clear()
            st.rerun()

    if page == "Visão geral":
        page_overview()
    elif page == "Estimativa de preço":
        page_prediction()
    else:
        page_model_performance()


if __name__ == "__main__":
    main()
