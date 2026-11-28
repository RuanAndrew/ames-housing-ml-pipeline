from __future__ import annotations

from typing import Any, Iterable

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

FALSE_NULL_CATEGORICAL_COLUMNS = (
    "Pool QC",
    "Misc Feature",
    "Alley",
    "Fence",
    "Fireplace Qu",
    "Mas Vnr Type",
)
IDENTIFIER_COLUMNS = ("Order", "PID")
ENGINEERED_FEATURES = ("Idade_da_Casa", "Anos_desde_Reforma")


def clean_dataset(
    data: pd.DataFrame,
    target: str = "SalePrice",
    *,
    drop_identifiers: bool = True,
) -> pd.DataFrame:
    """Aplica as mesmas regras de limpeza definidas no notebook.

    - valida e converte a variavel-alvo;
    - remove alvos ausentes e precos nao positivos;
    - transforma ausencias semanticas em "None" nas colunas listadas;
    - cria Idade_da_Casa e Anos_desde_Reforma;
    - remove Order e PID apenas do conjunto destinado ao ML.
    """
    if not isinstance(data, pd.DataFrame):
        raise TypeError("data deve ser um pandas.DataFrame.")
    if target not in data.columns:
        raise ValueError(
            f"A variavel-alvo '{target}' nao existe. "
            f"Colunas disponiveis: {data.columns.tolist()}"
        )

    df = data.copy()
    df[target] = pd.to_numeric(df[target], errors="coerce")
    df = df.dropna(subset=[target])
    df = df.loc[df[target] > 0].copy()

    for column in FALSE_NULL_CATEGORICAL_COLUMNS:
        if column in df.columns:
            df[column] = df[column].astype("object").fillna("None")

    if "Year Built" in df.columns and "Yr Sold" in df.columns:
        sold_year = pd.to_numeric(df["Yr Sold"], errors="coerce")
        built_year = pd.to_numeric(df["Year Built"], errors="coerce")
        df["Idade_da_Casa"] = sold_year - built_year

    if "Year Remod/Add" in df.columns and "Yr Sold" in df.columns:
        sold_year = pd.to_numeric(df["Yr Sold"], errors="coerce")
        remodel_year = pd.to_numeric(df["Year Remod/Add"], errors="coerce")
        df["Anos_desde_Reforma"] = sold_year - remodel_year

    if drop_identifiers:
        existing = [column for column in IDENTIFIER_COLUMNS if column in df.columns]
        df = df.drop(columns=existing)

    if df.empty:
        raise ValueError("Nenhum registro valido permaneceu apos a limpeza.")

    return df


def split_features_target(
    data: pd.DataFrame, target: str = "SalePrice"
) -> tuple[pd.DataFrame, pd.Series]:
    """Separa X e y depois da limpeza."""
    if target not in data.columns:
        raise ValueError(f"A variavel-alvo '{target}' nao existe no DataFrame.")
    X = data.drop(columns=[target]).copy()
    y = pd.to_numeric(data[target], errors="raise").copy()
    if X.shape[1] == 0:
        raise ValueError("O conjunto de atributos X esta vazio.")
    return X, y

def create_one_hot_encoder() -> OneHotEncoder:
    """Cria OneHotEncoder compativel com versoes recentes e anteriores."""
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:  # scikit-learn anterior a 1.2
        return OneHotEncoder(handle_unknown="ignore", sparse=False)

def infer_feature_columns(
    X_reference: pd.DataFrame,
) -> tuple[list[str], list[str]]:
    """Retorna colunas numericas e categoricas na ordem original."""
    numeric = X_reference.select_dtypes(include=[np.number]).columns.tolist()
    
    try:
        categorical = X_reference.select_dtypes(
            include=["object", "category", "bool", "str"]
        ).columns.tolist()
    except (TypeError, ValueError):
        categorical = X_reference.select_dtypes(
            include=["object", "category", "bool"]
        ).columns.tolist()

    unclassified = [c for c in X_reference.columns if c not in numeric + categorical]
    if unclassified:
        raise TypeError(
            "Existem atributos com dtype nao suportado pelo pre-processador: "
            f"{unclassified}. Converta-os para numerico, object, category ou bool."
        )
    return numeric, categorical

def create_preprocessor(X_reference: pd.DataFrame) -> ColumnTransformer:
    """Cria o pre-processador sem ajustar estatisticas nos dados completos."""
    numeric_features, categorical_features = infer_feature_columns(X_reference)
    transformers: list[tuple[str, Pipeline, list[str]]] = []

    if numeric_features:
        numeric_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )
        transformers.append(("num", numeric_pipeline, numeric_features))

    if categorical_features:
        categorical_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", create_one_hot_encoder()),
            ]
        )
        transformers.append(("cat", categorical_pipeline, categorical_features))

    if not transformers:
        raise ValueError(
            "Nenhum atributo numerico ou categorico foi encontrado em X."
        )

    return ColumnTransformer(transformers=transformers, remainder="drop")

def create_model_pipeline(model: Any, X_reference: pd.DataFrame) -> Pipeline:
    """Combina pre-processamento e estimador em um unico Pipeline sklearn."""
    return Pipeline(
        steps=[
            ("preprocessor", create_preprocessor(X_reference)),
            ("model", model),
        ]
    )

def validate_feature_frame(
    X: pd.DataFrame,
    expected_features: Iterable[str],
    *,
    allow_extra: bool = False,
) -> pd.DataFrame:
    """Valida e ordena as colunas recebidas para inferência."""

    if not isinstance(X, pd.DataFrame):
        raise TypeError(
            "A entrada de inferência deve ser um pandas.DataFrame."
        )

    if X.empty:
        raise ValueError(
            "O DataFrame de entrada não possui registros."
        )

    if X.columns.has_duplicates:
        duplicated = X.columns[X.columns.duplicated()].tolist()
        raise ValueError(
            f"Colunas duplicadas na entrada: {duplicated}"
        )

    expected = list(expected_features)

    if len(expected) != len(set(expected)):
        raise ValueError(
            "A lista de atributos esperados contém duplicatas."
        )

    missing = [column for column in expected if column not in X.columns]
    extra = [column for column in X.columns if column not in expected]

    if missing:
        raise ValueError(
            f"Atributos obrigatórios ausentes: {missing}"
        )

    if extra and not allow_extra:
        raise ValueError(
            f"Atributos não reconhecidos: {extra}"
        )

    return X.loc[:, expected].copy()

def build_feature_defaults(X_train: pd.DataFrame) -> dict[str, Any]:
    """Calcula valores padrao para formularios de inferencia.

    Numericos: mediana de treino. Categoricos/booleanos: moda de treino.
    Os valores sao calculados somente no conjunto de treinamento.
    """
    defaults: dict[str, Any] = {}
    numeric, categorical = infer_feature_columns(X_train)

    for column in numeric:
        value = pd.to_numeric(X_train[column], errors="coerce").median()
        defaults[column] = None if pd.isna(value) else float(value)

    for column in categorical:
        modes = X_train[column].mode(dropna=True)
        value = modes.iloc[0] if not modes.empty else "None"
        if isinstance(value, np.generic):
            value = value.item()
        defaults[column] = value

    return defaults
