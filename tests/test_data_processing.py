from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression

from src.data_processing import (
    build_feature_defaults,
    clean_dataset,
    create_model_pipeline,
    create_one_hot_encoder,
    create_preprocessor,
    infer_feature_columns,
    split_features_target,
    validate_feature_frame,
)

def test_clean_dataset_filters_invalid_targets_and_engineers_features() -> None:
    raw = pd.DataFrame(
        {
            "Order": [1, 2, 3],
            "PID": [1001, 1002, 1003],
            "SalePrice": [100_000, 0, None],
            "Year Built": [2000, 2001, 2002],
            "Year Remod/Add": [2005, 2002, 2003],
            "Yr Sold": [2008, 2009, 2010],
            "Alley": [None, "Pave", None],
            "Pool QC": [None, None, None],
        }
    )

    cleaned = clean_dataset(raw)

    assert len(cleaned) == 1
    assert "Order" not in cleaned.columns
    assert "PID" not in cleaned.columns
    assert cleaned.iloc[0]["Alley"] == "None"
    assert cleaned.iloc[0]["Pool QC"] == "None"
    assert cleaned.iloc[0]["Idade_da_Casa"] == 8
    assert cleaned.iloc[0]["Anos_desde_Reforma"] == 3


def test_clean_dataset_can_preserve_identifiers_when_requested() -> None:
    raw = pd.DataFrame(
        {"Order": [1], "PID": [123], "SalePrice": [100_000], "Lot Area": [8000]}
    )

    cleaned = clean_dataset(raw, drop_identifiers=False)

    assert cleaned.loc[0, "Order"] == 1
    assert cleaned.loc[0, "PID"] == 123


def test_clean_dataset_requires_target() -> None:
    with pytest.raises(ValueError, match="variavel-alvo"):
        clean_dataset(pd.DataFrame({"Lot Area": [8000]}))


def test_clean_dataset_rejects_empty_result() -> None:
    raw = pd.DataFrame({"SalePrice": [0, None, -10]})

    with pytest.raises(ValueError, match="Nenhum registro valido"):
        clean_dataset(raw)

def test_split_features_target_separates_target() -> None:
    frame = pd.DataFrame({"area": [100, 200], "SalePrice": [100_000, 150_000]})

    X, y = split_features_target(frame)

    assert list(X.columns) == ["area"]
    assert y.tolist() == [100_000, 150_000]

def test_split_features_target_requires_target() -> None:
    with pytest.raises(ValueError, match="variavel-alvo"):
        split_features_target(pd.DataFrame({"area": [100]}))

def test_infer_feature_columns_classifies_numeric_and_categorical() -> None:
    frame = pd.DataFrame(
        {
            "area": [100, 200],
            "bairro": ["A", "B"],
            "has_garage": [True, False],
        }
    )

    numeric, categorical = infer_feature_columns(frame)

    assert numeric == ["area"]
    assert set(categorical) == {"bairro", "has_garage"}

def test_infer_feature_columns_rejects_unsupported_dtype() -> None:
    frame = pd.DataFrame({"created_at": pd.to_datetime(["2020-01-01", "2021-01-01"])})

    with pytest.raises(TypeError, match="dtype nao suportado"):
        infer_feature_columns(frame)

def test_one_hot_encoder_ignores_unseen_categories() -> None:
    encoder = create_one_hot_encoder()
    encoder.fit(np.array([["A"], ["B"]]))

    transformed = encoder.transform(np.array([["C"]]))

    assert transformed.shape[0] == 1
    assert transformed.shape[1] == 2
    assert transformed.sum() == 0

def test_preprocessor_handles_missing_and_unseen_values() -> None:
    train = pd.DataFrame(
        {"area": [100.0, None, 300.0], "bairro": ["A", "B", "A"]}
    )
    preprocessor = create_preprocessor(train)
    preprocessor.fit(train)

    transformed = preprocessor.transform(
        pd.DataFrame({"area": [200.0, None], "bairro": ["C", "A"]})
    )

    assert transformed.shape[0] == 2
    assert transformed.shape[1] == 3
    assert np.isfinite(transformed).all()

def test_model_pipeline_fits_and_predicts() -> None:
    X = pd.DataFrame(
        {"area": [100.0, 150.0, 200.0, 250.0], "bairro": ["A", "A", "B", "B"]}
    )
    y = pd.Series([100_000, 120_000, 160_000, 180_000])
    pipeline = create_model_pipeline(LinearRegression(), X)

    pipeline.fit(X, y)
    predictions = pipeline.predict(X)

    assert len(predictions) == len(X)
    assert np.isfinite(predictions).all()

def test_validate_feature_frame_reorders_expected_columns() -> None:
    frame = pd.DataFrame({"bairro": ["A"], "area": [100]})

    validated = validate_feature_frame(frame, ["area", "bairro"])

    assert list(validated.columns) == ["area", "bairro"]
    assert validated.iloc[0].tolist() == [100, "A"]
    assert validated is not frame

def test_validate_feature_frame_rejects_missing_columns() -> None:
    with pytest.raises(ValueError):
        validate_feature_frame(
            pd.DataFrame({"area": [100]}),
            ["area", "bairro"],
        )

def test_validate_feature_frame_rejects_extra_columns_by_default() -> None:
    frame = pd.DataFrame({"area": [100], "bairro": ["A"], "extra": [1]})

    with pytest.raises(ValueError):
        validate_feature_frame(frame, ["area", "bairro"])

def test_validate_feature_frame_can_drop_extras_when_explicitly_allowed() -> None:
    frame = pd.DataFrame({"area": [100], "bairro": ["A"], "extra": [1]})

    validated = validate_feature_frame(
        frame, ["area", "bairro"], allow_extra=True
    )

    assert list(validated.columns) == ["area", "bairro"]

def test_validate_feature_frame_requires_dataframe() -> None:
    with pytest.raises(TypeError, match="pandas.DataFrame"):
        validate_feature_frame({"area": 100}, ["area"])  # type: ignore[arg-type]

def test_build_feature_defaults_uses_median_and_mode() -> None:
    train = pd.DataFrame(
        {
            "area": [100.0, 200.0, 300.0, None],
            "bairro": ["A", "B", "A", None],
        }
    )

    defaults = build_feature_defaults(train)

    assert defaults["area"] == 200.0
    assert defaults["bairro"] == "A"
