from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
import pytest
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from src.predict import AmesHousingPredictor, predict_one

def _write_artifacts(directory: Path) -> Path:
    directory.mkdir(parents=True, exist_ok=True)

    X_train = pd.DataFrame({"area": [100.0, 200.0, 300.0]})
    y_train = [100_000.0, 150_000.0, 200_000.0]
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numeric",
                Pipeline([("imputer", SimpleImputer(strategy="median"))]),
                ["area"],
            )
        ]
    )
    pipeline = Pipeline(
        [
            ("preprocessor", preprocessor),
            ("model", DummyRegressor(strategy="mean")),
        ]
    )
    pipeline.fit(X_train, y_train)
    joblib.dump(pipeline, directory / "model_pipeline.joblib")

    metadata = {
        "feature_names": ["area"],
        "feature_defaults": {"area": 200.0},
        "target": "SalePrice",
        "selected_model": "DummyRegressor (teste)",
    }
    metrics = {"prediction_band": {"radius": 25_000.0}}
    (directory / "metadata.json").write_text(
        json.dumps(metadata), encoding="utf-8"
    )
    (directory / "metrics.json").write_text(
        json.dumps(metrics), encoding="utf-8"
    )
    return directory

@pytest.fixture
def artifacts_dir(tmp_path: Path) -> Path:
    return _write_artifacts(tmp_path / "artifacts")

def test_predictor_loads_pipeline_and_metadata(artifacts_dir: Path) -> None:
    predictor = AmesHousingPredictor(artifacts_dir)

    assert predictor.feature_names == ["area"]
    assert predictor.get_feature_defaults() == {"area": 200.0}

def test_predict_accepts_mapping(artifacts_dir: Path) -> None:
    predictor = AmesHousingPredictor(artifacts_dir)

    result = predictor.predict({"area": 250.0})

    assert len(result) == 1
    assert result[0] == pytest.approx(150_000.0)

def test_predict_accepts_dataframe_with_multiple_rows(artifacts_dir: Path) -> None:
    predictor = AmesHousingPredictor(artifacts_dir)
    frame = pd.DataFrame({"area": [100.0, 300.0]})

    result = predictor.predict(frame)

    assert result == pytest.approx([150_000.0, 150_000.0])

def test_predict_rejects_missing_feature(artifacts_dir: Path) -> None:
    predictor = AmesHousingPredictor(artifacts_dir)

    with pytest.raises(ValueError):
        predictor.predict({"lot_area": 8000})

def test_predict_rejects_unexpected_feature(artifacts_dir: Path) -> None:
    predictor = AmesHousingPredictor(artifacts_dir)

    with pytest.raises(ValueError):
        predictor.predict({"area": 200.0, "unknown": 1})

def test_prepare_input_can_allow_and_remove_extra_columns(artifacts_dir: Path) -> None:
    predictor = AmesHousingPredictor(artifacts_dir)
    validated = predictor.prepare_input(
        {"area": 200.0, "extra": "ignored"}, allow_extra=True
    )

    assert list(validated.columns) == ["area"]

def test_predict_with_error_band_returns_documented_bounds(artifacts_dir: Path) -> None:
    predictor = AmesHousingPredictor(artifacts_dir)

    result = predictor.predict_with_error_band({"area": 200.0})[0]

    assert result["prediction"] == pytest.approx(150_000.0)
    assert result["lower_bound"] == pytest.approx(125_000.0)
    assert result["upper_bound"] == pytest.approx(175_000.0)
    assert result["error_band_radius"] == pytest.approx(25_000.0)

def test_get_feature_defaults_returns_a_copy(artifacts_dir: Path) -> None:
    predictor = AmesHousingPredictor(artifacts_dir)
    defaults = predictor.get_feature_defaults()
    defaults["area"] = -1

    assert predictor.get_feature_defaults()["area"] == 200.0

def test_predict_one_returns_first_prediction_with_band(artifacts_dir: Path) -> None:
    result = predict_one({"area": 200.0}, artifacts_dir=artifacts_dir)

    assert result["prediction"] == pytest.approx(150_000.0)
    assert result["lower_bound"] == pytest.approx(125_000.0)

def test_predictor_reports_missing_artifacts(tmp_path: Path) -> None:
    empty_directory = tmp_path / "empty"
    empty_directory.mkdir()

    with pytest.raises(FileNotFoundError):
        AmesHousingPredictor(empty_directory)
