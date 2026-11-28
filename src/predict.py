from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

import joblib
import pandas as pd

from src.config import settings
from src.data_processing import validate_feature_frame

class AmesHousingPredictor:
    """Classe para encapsular o pipeline de pre-processamento e modelo treinado."""

    def __init__(self, artifacts_dir: str | Path = settings.artifacts_dir) -> None:
        self.artifacts_dir = Path(artifacts_dir)
        model_path = self.artifacts_dir / "model_pipeline.joblib"
        metadata_path = self.artifacts_dir / "metadata.json"
        metrics_path = self.artifacts_dir / "metrics.json"

        missing = [
            str(path)
            for path in (model_path, metadata_path, metrics_path)
            if not path.is_file()
        ]
        if missing:
            raise FileNotFoundError(
                "Artefatos incompletos. Arquivos ausentes: " + ", ".join(missing)
            )

        self.pipeline = joblib.load(model_path)
        self.metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        self.metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        self.feature_names = self.metadata["feature_names"]

    def prepare_input(
        self,
        data: pd.DataFrame | Mapping[str, Any],
        *,
        allow_extra: bool = False,
    ) -> pd.DataFrame:
        if isinstance(data, Mapping):
            X = pd.DataFrame([dict(data)])
        elif isinstance(data, pd.DataFrame):
            X = data.copy()
        else:
            raise TypeError("A entrada deve ser um dict ou pandas.DataFrame.")
        return validate_feature_frame(
            X, self.feature_names, allow_extra=allow_extra
        )

    def predict(self, data: pd.DataFrame | Mapping[str, Any]) -> list[float]:
        X = self.prepare_input(data)
        predictions = self.pipeline.predict(X)
        return [float(value) for value in predictions]

    def predict_with_error_band(
        self,
        data: pd.DataFrame | Mapping[str, Any],
    ) -> list[dict[str, float]]:
        predictions = self.predict(data)
        radius = float(self.metrics["prediction_band"]["radius"])
        return [
            {
                "prediction": prediction,
                "lower_bound": max(0.0, prediction - radius),
                "upper_bound": prediction + radius,
                "error_band_radius": radius,
            }
            for prediction in predictions
        ]

    def get_feature_defaults(self) -> dict[str, Any]:
        return dict(self.metadata.get("feature_defaults", {}))


def predict_one(
    data: Mapping[str, Any],
    artifacts_dir: str | Path = settings.artifacts_dir,
) -> dict[str, float]:
    predictor = AmesHousingPredictor(artifacts_dir)
    return predictor.predict_with_error_band(data)[0]
