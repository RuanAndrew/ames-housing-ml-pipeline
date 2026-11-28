"""Treinamento reproduzivel, comparacao de modelos e persistencia de artefatos."""

from __future__ import annotations

import argparse
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import optuna
import pandas as pd
from optuna.samplers import TPESampler
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsRegressor

from src.config import settings
from src.data_processing import (
    build_feature_defaults,
    clean_dataset,
    create_model_pipeline,
    infer_feature_columns,
    split_features_target,
)
from src.etl import load_raw_dataset
from src.evaluation import (
    absolute_error_quantile,
    calculate_regression_metrics,
    calculate_rmse,
)

optuna.logging.set_verbosity(optuna.logging.WARNING)
LOGGER = logging.getLogger("ames_housing.train")


def compare_outlier_filter_cv(
    X_data: pd.DataFrame,
    y_data: pd.Series,
    threshold: float,
    cv_strategy: KFold,
    *,
    random_state: int = settings.random_state,
) -> pd.DataFrame:
    """Replica a analise de sensibilidade: remove extremos apenas do treino."""
    if "Gr Liv Area" not in X_data.columns:
        return pd.DataFrame()

    results: list[dict[str, Any]] = []
    comparison_model = RandomForestRegressor(
        n_estimators=200, random_state=random_state, n_jobs=-1
    )

    for fold, (train_idx, valid_idx) in enumerate(cv_strategy.split(X_data), start=1):
        X_fold_train = X_data.iloc[train_idx]
        y_fold_train = y_data.iloc[train_idx]
        X_fold_valid = X_data.iloc[valid_idx]
        y_fold_valid = y_data.iloc[valid_idx]

        pipeline_all = create_model_pipeline(comparison_model, X_fold_train)
        pipeline_all.fit(X_fold_train, y_fold_train)
        predictions_all = pipeline_all.predict(X_fold_valid)

        filter_mask = X_fold_train["Gr Liv Area"].isna() | (
            X_fold_train["Gr Liv Area"] <= threshold
        )
        X_fold_filtered = X_fold_train.loc[filter_mask]
        y_fold_filtered = y_fold_train.loc[filter_mask]
        removed_count = len(X_fold_train) - len(X_fold_filtered)

        if len(X_fold_filtered) < 10:
            raise ValueError("Quantidade insuficiente apos filtragem de outliers.")

        pipeline_filtered = create_model_pipeline(comparison_model, X_fold_filtered)
        pipeline_filtered.fit(X_fold_filtered, y_fold_filtered)
        predictions_filtered = pipeline_filtered.predict(X_fold_valid)

        valid_inlier_mask = X_fold_valid["Gr Liv Area"].isna() | (
            X_fold_valid["Gr Liv Area"] <= threshold
        )
        if valid_inlier_mask.any():
            rmse_all_inliers = calculate_rmse(
                y_fold_valid.loc[valid_inlier_mask],
                predictions_all[valid_inlier_mask.to_numpy()],
            )
            rmse_filtered_inliers = calculate_rmse(
                y_fold_valid.loc[valid_inlier_mask],
                predictions_filtered[valid_inlier_mask.to_numpy()],
            )
        else:
            rmse_all_inliers = np.nan
            rmse_filtered_inliers = np.nan

        results.append(
            {
                "Fold": fold,
                "Removidos no treino": removed_count,
                "RMSE todos - validacao completa": calculate_rmse(
                    y_fold_valid, predictions_all
                ),
                "RMSE filtrado - validacao completa": calculate_rmse(
                    y_fold_valid, predictions_filtered
                ),
                "RMSE todos - validacao sem extremos": rmse_all_inliers,
                "RMSE filtrado - validacao sem extremos": rmse_filtered_inliers,
            }
        )

    return pd.DataFrame(results)


def _cv_rmse(
    estimator: Any,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    cv: KFold,
) -> tuple[float, float]:
    pipeline = create_model_pipeline(estimator, X_train)
    scores = cross_val_score(
        pipeline,
        X_train,
        y_train,
        cv=cv,
        scoring=settings.scoring,
        n_jobs=settings.cv_n_jobs,
    )
    return float(-scores.mean()), float(scores.std())


def _optimize_models(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    cv: KFold,
    n_trials: int,
) -> tuple[dict[str, Any], dict[str, float], dict[str, dict[str, Any]]]:
    """Executa as tres buscas Optuna do notebook; n_trials=0 pula a otimizacao."""
    if n_trials <= 0:
        return {}, {}, {}

    def objective(estimator: Any) -> float:
        mean_rmse, _ = _cv_rmse(estimator, X_train, y_train, cv)
        return mean_rmse

    best_estimators: dict[str, Any] = {}
    best_scores: dict[str, float] = {}
    best_params: dict[str, dict[str, Any]] = {}

    def run_study(name: str, objective_factory, seed: int) -> optuna.Study:
        study = optuna.create_study(
            direction="minimize", sampler=TPESampler(seed=seed)
        )
        study.optimize(objective_factory, n_trials=n_trials)
        LOGGER.info("Optuna %s: melhor RMSE CV %.2f", name, study.best_value)
        return study

    def objective_rf(trial: optuna.Trial) -> float:
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 100, 400, step=50),
            "max_depth": trial.suggest_int("max_depth", 5, 40),
            "min_samples_split": trial.suggest_int("min_samples_split", 2, 20),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 10),
            "max_features": trial.suggest_float("max_features", 0.4, 1.0),
        }
        model = RandomForestRegressor(
            random_state=settings.random_state, n_jobs=-1, **params
        )
        return objective(model)

    study_rf = run_study("Random Forest", objective_rf, settings.random_state)
    best_estimators["Random Forest (otimizado)"] = RandomForestRegressor(
        random_state=settings.random_state, n_jobs=-1, **study_rf.best_params
    )
    best_scores["Random Forest (otimizado)"] = float(study_rf.best_value)
    best_params["Random Forest (otimizado)"] = dict(study_rf.best_params)

    def objective_gb(trial: optuna.Trial) -> float:
        params = {
            "loss": trial.suggest_categorical(
                "loss", ["squared_error", "absolute_error", "huber"]
            ),
            "learning_rate": trial.suggest_float(
                "learning_rate", 0.01, 0.2, log=True
            ),
            "n_estimators": trial.suggest_int("n_estimators", 50, 400),
            "max_depth": trial.suggest_int("max_depth", 2, 5),
            "min_samples_split": trial.suggest_int("min_samples_split", 2, 20),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 10),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        }
        return objective(
            GradientBoostingRegressor(random_state=settings.random_state, **params)
        )

    study_gb = run_study("Gradient Boosting", objective_gb, settings.random_state + 1)
    best_estimators["Gradient Boosting (otimizado)"] = GradientBoostingRegressor(
        random_state=settings.random_state, **study_gb.best_params
    )
    best_scores["Gradient Boosting (otimizado)"] = float(study_gb.best_value)
    best_params["Gradient Boosting (otimizado)"] = dict(study_gb.best_params)

    def objective_knn(trial: optuna.Trial) -> float:
        params = {
            "n_neighbors": trial.suggest_int("n_neighbors", 3, 35),
            "weights": trial.suggest_categorical("weights", ["uniform", "distance"]),
            "p": trial.suggest_int("p", 1, 2),
        }
        return objective(KNeighborsRegressor(**params))

    study_knn = run_study("KNN", objective_knn, settings.random_state + 2)
    best_estimators["KNN (otimizado)"] = KNeighborsRegressor(**study_knn.best_params)
    best_scores["KNN (otimizado)"] = float(study_knn.best_value)
    best_params["KNN (otimizado)"] = dict(study_knn.best_params)

    return best_estimators, best_scores, best_params


def train_model(
    data: pd.DataFrame,
    *,
    output_dir: str | Path = settings.artifacts_dir,
    n_trials: int = settings.n_trials,
    run_outlier_sensitivity: bool = settings.run_outlier_sensitivity,
) -> dict[str, Any]:
    """Treina, compara, avalia e salva os artefatos do experimento."""
    cleaned = clean_dataset(data, settings.target, drop_identifiers=True)
    X, y = split_features_target(cleaned, settings.target)
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=settings.test_size,
        random_state=settings.random_state,
    )
    cv = KFold(
        n_splits=settings.n_splits,
        shuffle=True,
        random_state=settings.random_state,
    )

    # Baseline e modelos padrao: mesma estrutura de preprocessing do notebook.
    baseline_model = DummyRegressor(strategy="median")
    baseline_cv_rmse, baseline_cv_std = _cv_rmse(
        baseline_model, X_train, y_train, cv
    )

    base_models: dict[str, Any] = {
        "Random Forest (padrao)": RandomForestRegressor(
            random_state=settings.random_state, n_jobs=-1
        ),
        "Gradient Boosting (padrao)": GradientBoostingRegressor(
            random_state=settings.random_state
        ),
        "KNN (padrao)": KNeighborsRegressor(n_neighbors=5),
    }

    candidate_estimators: dict[str, Any] = {
        "DummyRegressor (mediana)": baseline_model
    }
    candidate_cv_scores: dict[str, float] = {
        "DummyRegressor (mediana)": baseline_cv_rmse
    }
    cv_rows: list[dict[str, Any]] = [
        {
            "Modelo": "DummyRegressor (mediana)",
            "Abordagem": "Baseline",
            "RMSE medio CV": baseline_cv_rmse,
            "Desvio padrao": baseline_cv_std,
        }
    ]

    for name, model in base_models.items():
        LOGGER.info("Avaliando %s", name)
        mean_rmse, std_rmse = _cv_rmse(model, X_train, y_train, cv)
        candidate_estimators[name] = model
        candidate_cv_scores[name] = mean_rmse
        cv_rows.append(
            {
                "Modelo": name,
                "Abordagem": "Padrao",
                "RMSE medio CV": mean_rmse,
                "Desvio padrao": std_rmse,
            }
        )

    optimized_models, optimized_scores, best_params = _optimize_models(
        X_train, y_train, cv, n_trials
    )
    for name, model in optimized_models.items():
        LOGGER.info("Reavaliando %s", name)
        mean_rmse, std_rmse = _cv_rmse(model, X_train, y_train, cv)
        candidate_estimators[name] = model
        candidate_cv_scores[name] = mean_rmse
        cv_rows.append(
            {
                "Modelo": name,
                "Abordagem": "Optuna",
                "RMSE medio CV": mean_rmse,
                "Desvio padrao": std_rmse,
                "RMSE objetivo Optuna": optimized_scores[name],
            }
        )

    cv_results = (
        pd.DataFrame(cv_rows)
        .sort_values("RMSE medio CV")
        .reset_index(drop=True)
    )
    selected_model_name = min(candidate_cv_scores, key=candidate_cv_scores.get)
    selected_model = candidate_estimators[selected_model_name]
    selected_cv_rmse = candidate_cv_scores[selected_model_name]

    final_pipeline = create_model_pipeline(selected_model, X_train)
    final_pipeline.fit(X_train, y_train)
    y_pred = final_pipeline.predict(X_test)
    final_metrics = calculate_regression_metrics(y_test, y_pred)

    baseline_test_pipeline = create_model_pipeline(
        DummyRegressor(strategy="median"), X_train
    )
    baseline_test_pipeline.fit(X_train, y_train)
    baseline_predictions = baseline_test_pipeline.predict(X_test)
    baseline_test_metrics = calculate_regression_metrics(y_test, baseline_predictions)

    predictions_df = pd.DataFrame(
        {
            "Real": y_test.to_numpy(),
            "Previsto": y_pred,
            "Residual": y_test.to_numpy() - y_pred,
        },
        index=y_test.index,
    )

    permutation_df = pd.DataFrame()
    if not isinstance(final_pipeline.named_steps["model"], DummyRegressor):
        permutation = permutation_importance(
            final_pipeline,
            X_test,
            y_test,
            scoring=settings.scoring,
            n_repeats=settings.n_repeats_importance,
            random_state=settings.random_state,
            n_jobs=-1,
        )
        permutation_df = (
            pd.DataFrame(
                {
                    "Atributo": X_test.columns,
                    "Importancia media": permutation.importances_mean,
                    "Desvio padrao": permutation.importances_std,
                }
            )
            .sort_values("Importancia media", ascending=False)
            .reset_index(drop=True)
        )

    outlier_df = pd.DataFrame()
    if run_outlier_sensitivity and "Gr Liv Area" in X_train.columns:
        outlier_df = compare_outlier_filter_cv(
            X_train,
            y_train,
            settings.gr_liv_area_threshold,
            cv,
        )

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    joblib.dump(final_pipeline, output_path / "model_pipeline.joblib")
    cv_results.to_csv(output_path / "cross_validation_results.csv", index=False)
    predictions_df.to_csv(output_path / "test_predictions.csv", index_label="index")
    if not permutation_df.empty:
        permutation_df.to_csv(output_path / "permutation_importance.csv", index=False)
    if not outlier_df.empty:
        outlier_df.to_csv(output_path / "outlier_sensitivity.csv", index=False)

    abs_error_q90 = absolute_error_quantile(y_test, y_pred, quantile=0.90)
    metrics_payload = {
        "selected_model": selected_model_name,
        "cv_rmse": float(selected_cv_rmse),
        "test": final_metrics,
        "baseline_test": baseline_test_metrics,
        "test_absolute_error_q90": abs_error_q90,
        "prediction_band": {
            "method": "quantile_90_absolute_error_on_holdout",
            "radius": abs_error_q90,
            "interpretation": (
                "Faixa empirica de erro absoluto do holdout; nao e intervalo "
                "de confianca estatistico nem garantia individual."
            ),
        },
    }
    (output_path / "metrics.json").write_text(
        json.dumps(metrics_payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    numeric_features, categorical_features = infer_feature_columns(X_train)
    metadata = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_handle": settings.dataset_handle,
        "target": settings.target,
        "selected_model": selected_model_name,
        "feature_names": X_train.columns.tolist(),
        "numeric_features": numeric_features,
        "categorical_features": categorical_features,
        "feature_defaults": build_feature_defaults(X_train),
        "training": {
            "random_state": settings.random_state,
            "test_size": settings.test_size,
            "cross_validation_splits": settings.n_splits,
            "optuna_trials_per_model": n_trials,
            "scoring": settings.scoring,
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
            "input_rows_after_cleaning": int(len(cleaned)),
        },
        "best_optuna_params": best_params,
        "outlier_analysis": {
            "attribute": "Gr Liv Area",
            "threshold": settings.gr_liv_area_threshold,
            "automatic_filter_applied": False,
            "executed": not outlier_df.empty,
        },
        "artifact": "model_pipeline.joblib",
    }
    (output_path / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )

    return {
        "selected_model": selected_model_name,
        "cv_rmse": selected_cv_rmse,
        "test_metrics": final_metrics,
        "baseline_test_metrics": baseline_test_metrics,
        "artifacts_dir": str(output_path.resolve()),
        "cv_results": cv_results,
        "permutation_importance": permutation_df,
        "outlier_sensitivity": outlier_df,
    }


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    parser = argparse.ArgumentParser(description="Treina modelos Ames Housing")
    parser.add_argument("--csv", dest="csv_path", help="CSV local; sem isso baixa via KaggleHub")
    parser.add_argument("--n-trials", type=int, default=settings.n_trials)
    parser.add_argument(
        "--skip-outlier-analysis",
        action="store_true",
        help="Pula a analise de sensibilidade de Gr Liv Area.",
    )
    parser.add_argument(
        "--output-dir", default=str(settings.artifacts_dir), help="Diretorio dos artefatos"
    )
    args = parser.parse_args()

    raw_df, csv_path = load_raw_dataset(args.csv_path)
    LOGGER.info("Dataset carregado: %s (%s linhas)", csv_path, len(raw_df))
    result = train_model(
        raw_df,
        output_dir=args.output_dir,
        n_trials=args.n_trials,
        run_outlier_sensitivity=(
            settings.run_outlier_sensitivity and not args.skip_outlier_analysis
        ),
    )
    print("\nTreinamento concluido")
    print(f"Modelo selecionado: {result['selected_model']}")
    print(f"RMSE CV: {result['cv_rmse']:,.2f}")
    for metric, value in result["test_metrics"].items():
        print(f"{metric}: {value:,.4f}")
    print(f"Artefatos: {result['artifacts_dir']}")


if __name__ == "__main__":
    main()
