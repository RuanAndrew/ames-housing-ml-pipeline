from pathlib import Path
import json
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import kagglehub
import optuna
from IPython.display import display
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import train_test_split, KFold, cross_val_score
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.inspection import permutation_importance
from optuna.samplers import TPESampler

warnings.filterwarnings("ignore", category=FutureWarning)
optuna.logging.set_verbosity(optuna.logging.WARNING)

print("Dependências importadas com sucesso.")

RANDOM_STATE = 42
DATASET_HANDLE = "shashanknecrothapa/ames-housing-dataset"
CSV_FILENAME = None
TARGET = "SalePrice"
TEST_SIZE = 0.20
N_SPLITS = 5
N_TRIALS = 50
CV_N_JOBS = 1
RUN_OUTLIER_SENSITIVITY = True
GR_LIV_AREA_THRESHOLD = 4000
N_REPEATS_IMPORTANCE = 10
TOP_FEATURES = 15
SAVE_ARTIFACTS = True
ARTIFACT_DIR = Path("artifacts")
SCORING = "neg_root_mean_squared_error"

print("Configurações carregadas.")

dataset_path = Path(kagglehub.dataset_download(DATASET_HANDLE))
csv_files = sorted(dataset_path.rglob("*.csv"))

if not csv_files:
    raise FileNotFoundError("Nenhum arquivo CSV foi encontrado no dataset.")

if CSV_FILENAME is not None:
    matching_files = [file for file in csv_files if file.name == CSV_FILENAME]
    if not matching_files:
        raise FileNotFoundError(f"O arquivo {CSV_FILENAME} não foi encontrado.")
    csv_file_path = matching_files[0]
elif len(csv_files) == 1:
    csv_file_path = csv_files[0]
else:
    available_files = [file.name for file in csv_files]
    raise ValueError(
        "Foram encontrados vários arquivos CSV. "
        f"Defina CSV_FILENAME. Arquivos: {available_files}"
    )

df = pd.read_csv(csv_file_path)

print(f"Dataset carregado: {csv_file_path}")
print(f"Quantidade de registros: {len(df)}")
print(f"Quantidade de atributos: {len(df.columns)}")
display(df.head())

if TARGET not in df.columns:
    raise ValueError(
        f"A variável-alvo '{TARGET}' não existe no dataset. "
        f"Colunas disponíveis: {df.columns.tolist()}"
    )

original_rows = len(df)
df[TARGET] = pd.to_numeric(df[TARGET], errors="coerce")
missing_target_count = df[TARGET].isna().sum()
df = df.dropna(subset=[TARGET]).copy()
invalid_target_count = (df[TARGET] <= 0).sum()
df = df.loc[df[TARGET] > 0].copy()

print("--- Validação da variável-alvo ---")
print(f"Registros originais: {original_rows}")
print(f"Alvos ausentes/inválidos: {missing_target_count}")
print(f"Preços não positivos: {invalid_target_count}")
print(f"Registros restantes: {len(df)}")

cols_to_drop = ["Order", "PID"]
existing_cols_to_drop = [col for col in cols_to_drop if col in df.columns]
df = df.drop(columns=existing_cols_to_drop)

print("Colunas removidas:", existing_cols_to_drop)

falsos_nulos = [
    "Pool QC",
    "Misc Feature",
    "Alley",
    "Fence",
    "Fireplace Qu",
    "Mas Vnr Type",
]
cols_to_fill = [col for col in falsos_nulos if col in df.columns]

for col in cols_to_fill:
    df[col] = df[col].astype("object").fillna("None")

print("Colunas com ausência semântica tratada:")
print(cols_to_fill)

if "Year Built" in df.columns and "Yr Sold" in df.columns:
    df["Idade_da_Casa"] = (
        pd.to_numeric(df["Yr Sold"], errors="coerce")
        - pd.to_numeric(df["Year Built"], errors="coerce")
    )

if "Year Remod/Add" in df.columns and "Yr Sold" in df.columns:
    df["Anos_desde_Reforma"] = (
        pd.to_numeric(df["Yr Sold"], errors="coerce")
        - pd.to_numeric(df["Year Remod/Add"], errors="coerce")
    )

print("Engenharia de atributos concluída.")
display(
    df[
        [
            col
            for col in ["Idade_da_Casa", "Anos_desde_Reforma"]
            if col in df.columns
        ]
    ].describe()
)

missing_data = df.isnull().mean().mul(100).sort_values(ascending=False)
missing_data = missing_data[missing_data > 0]

print("Atributos com valores ausentes:")
display(missing_data.to_frame(name="Percentual de ausência (%)"))

if not missing_data.empty:
    plt.figure(figsize=(12, 6))
    missing_data.head(30).sort_values().plot(kind="barh")
    plt.xlabel("Valores ausentes (%)")
    plt.ylabel("Atributos")
    plt.title("Distribuição de Valores Ausentes")
    plt.tight_layout()
    plt.show()
else:
    print("Nenhum valor ausente encontrado.")

numeric_columns = df.select_dtypes(include=np.number).columns

print("--- Estatísticas descritivas ---")
display(df[numeric_columns].describe().T)

plt.figure(figsize=(9, 5))
plt.hist(df[TARGET], bins=40, edgecolor="black", alpha=0.8)
plt.xlabel("Preço de venda")
plt.ylabel("Quantidade de imóveis")
plt.title("Distribuição dos Preços dos Imóveis")
plt.tight_layout()
plt.show()

if "Gr Liv Area" in df.columns:
    plt.figure(figsize=(9, 5))
    plt.scatter(df["Gr Liv Area"], df[TARGET], alpha=0.5)
    plt.xlabel("Área habitável (Gr Liv Area)")
    plt.ylabel("Preço de venda")
    plt.title("Área Habitável vs. Preço de Venda")
    plt.tight_layout()
    plt.show()

if "Neighborhood" in df.columns:
    neighborhood_counts = df["Neighborhood"].value_counts().head(15)
    plt.figure(figsize=(10, 6))
    neighborhood_counts.sort_values().plot(kind="barh")
    plt.xlabel("Quantidade de imóveis")
    plt.ylabel("Bairro")
    plt.title("Top 15 Bairros por Quantidade de Imóveis")
    plt.tight_layout()
    plt.show()

correlations = (
    df.select_dtypes(include=np.number)
    .corr(numeric_only=True)[TARGET]
    .drop(TARGET)
    .abs()
    .sort_values(ascending=False)
    .head(15)
)

display(correlations.to_frame(name="Correlação absoluta com SalePrice"))

plt.figure(figsize=(10, 6))
correlations.sort_values().plot(kind="barh")
plt.xlabel("Correlação absoluta")
plt.ylabel("Atributo")
plt.title("Atributos com Maior Correlação Linear com SalePrice")
plt.tight_layout()
plt.show()

if "Gr Liv Area" in df.columns:
    candidate_outliers = df[df["Gr Liv Area"] > GR_LIV_AREA_THRESHOLD]
    print("--- Investigação de área habitável ---")
    print(f"Limite investigado: {GR_LIV_AREA_THRESHOLD}")
    print(f"Registros acima do limite: {len(candidate_outliers)}")
    print(
        f"Percentual do dataset: "
        f"{len(candidate_outliers) / len(df) * 100:.3f}%"
    )
    display(
        candidate_outliers[
            [
                col
                for col in ["Gr Liv Area", TARGET, "Neighborhood", "Overall Qual"]
                if col in candidate_outliers.columns
            ]
        ]
    )

    plt.figure(figsize=(9, 5))
    plt.boxplot(df["Gr Liv Area"].dropna(), showfliers=True)
    plt.ylabel("Área habitável")
    plt.title("Boxplot — Gr Liv Area")
    plt.tight_layout()
    plt.show()
else:
    print(
        "Gr Liv Area não está disponível. "
        "A análise específica de área será ignorada."
    )

X = df.drop(columns=[TARGET])
y = df[TARGET]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
)

print("--- Divisão dos Dados ---")
print(f"Treinamento: {X_train.shape}")
print(f"Teste: {X_test.shape}")
print(f"Percentual de treinamento: {len(X_train) / len(df) * 100:.1f}%")
print(f"Percentual de teste: {len(X_test) / len(df) * 100:.1f}%")


def create_one_hot_encoder():
    """
    Cria OneHotEncoder compatível com diferentes versões
    do Scikit-learn.
    """
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


def create_preprocessor(X_reference):
    """
    Cria o pré-processador a partir dos tipos de atributos.

    As operações de imputação, escala e codificação serão
    ajustadas somente durante o fit do pipeline.
    """
    numeric_features = (
        X_reference.select_dtypes(include=np.number).columns.tolist()
    )
    categorical_features = (
        X_reference.select_dtypes(include=["object", "category", "bool"])
        .columns.tolist()
    )

    transformers = []

    if numeric_features:
        numeric_transformer = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )
        transformers.append(("num", numeric_transformer, numeric_features))

    if categorical_features:
        categorical_transformer = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", create_one_hot_encoder()),
            ]
        )
        transformers.append(
            ("cat", categorical_transformer, categorical_features)
        )

    if not transformers:
        raise ValueError(
            "Nenhum atributo numérico ou categórico foi encontrado."
        )

    preprocessor = ColumnTransformer(
        transformers=transformers, remainder="drop"
    )
    return preprocessor


def create_model_pipeline(model, X_reference):
    """
    Constrói um pipeline independente para cada modelo.
    """
    return Pipeline(
        steps=[
            ("preprocessor", create_preprocessor(X_reference)),
            ("model", model),
        ]
    )


print("Funções de pré-processamento definidas.")
print(
    "Atributos numéricos:",
    X_train.select_dtypes(include=np.number).shape[1],
)
print(
    "Atributos categóricos:",
    X_train.select_dtypes(include=["object", "category", "bool"]).shape[1],
)

cv = KFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)

print(f"Validação cruzada: {N_SPLITS}-Fold")
print(f"Scoring: {SCORING}")

baseline_model = DummyRegressor(strategy="median")
baseline_pipeline = create_model_pipeline(baseline_model, X_train)
baseline_scores = cross_val_score(
    baseline_pipeline,
    X_train,
    y_train,
    cv=cv,
    scoring=SCORING,
    n_jobs=CV_N_JOBS,
)
baseline_cv_rmse = -baseline_scores.mean()

print("--- Baseline ---")
print(f"RMSE médio CV: {baseline_cv_rmse:,.2f}")
print(f"Desvio padrão: {baseline_scores.std():,.2f}")


def calculate_rmse(y_true, y_pred):
    """
    Calcula RMSE.
    """
    return np.sqrt(mean_squared_error(y_true, y_pred))


def compare_outlier_filter_cv(X_data, y_data, threshold, cv_strategy):
    """
    Compara o treinamento com e sem filtragem de candidatos
    a outliers de Gr Liv Area.

    Os registros extremos são removidos somente do treinamento.

    A validação permanece idêntica para ambas as estratégias.
    """
    results = []
    comparison_model = RandomForestRegressor(
        n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1
    )

    for fold, (train_idx, valid_idx) in enumerate(
        cv_strategy.split(X_data), start=1
    ):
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
            raise ValueError(
                "Quantidade insuficiente de registros após filtragem."
            )

        pipeline_filtered = create_model_pipeline(
            comparison_model, X_fold_filtered
        )
        pipeline_filtered.fit(X_fold_filtered, y_fold_filtered)
        predictions_filtered = pipeline_filtered.predict(X_fold_valid)

        rmse_all_full = calculate_rmse(y_fold_valid, predictions_all)
        rmse_filtered_full = calculate_rmse(y_fold_valid, predictions_filtered)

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
                "RMSE todos - validação completa": rmse_all_full,
                "RMSE filtrado - validação completa": rmse_filtered_full,
                "RMSE todos - validação sem extremos": rmse_all_inliers,
                "RMSE filtrado - validação sem extremos": rmse_filtered_inliers,
            }
        )

    return pd.DataFrame(results)


outlier_comparison_df = pd.DataFrame()

if RUN_OUTLIER_SENSITIVITY and "Gr Liv Area" in X_train.columns:
    total_candidates = (
        X_train["Gr Liv Area"] > GR_LIV_AREA_THRESHOLD
    ).sum()
    print(f"Candidatos a outliers no treinamento: {total_candidates}")

    outlier_comparison_df = compare_outlier_filter_cv(
        X_train, y_train, GR_LIV_AREA_THRESHOLD, cv
    )

    print("\nResultados por fold:")
    display(outlier_comparison_df)

    print("\nMédias das métricas:")
    display(
        outlier_comparison_df.drop(columns=["Fold"]).mean().to_frame(name="Média")
    )
else:
    print(
        "Análise de sensibilidade de outliers desativada "
        "ou atributo Gr Liv Area indisponível."
    )

base_models = {
    "Random Forest (padrão)": RandomForestRegressor(
        random_state=RANDOM_STATE, n_jobs=-1
    ),
    "Gradient Boosting (padrão)": GradientBoostingRegressor(
        random_state=RANDOM_STATE
    ),
    "KNN (padrão)": KNeighborsRegressor(n_neighbors=5),
}


def evaluate_cv_model(estimator, X_data, y_data, cv_strategy):
    """
    Executa validação cruzada e retorna RMSE médio e desvio padrão.
    """
    pipeline = create_model_pipeline(estimator, X_data)
    scores = cross_val_score(
        pipeline,
        X_data,
        y_data,
        cv=cv_strategy,
        scoring=SCORING,
        n_jobs=CV_N_JOBS,
    )
    return {
        "RMSE médio": float(-scores.mean()),
        "Desvio padrão": float(scores.std()),
    }


cv_results = []
candidate_estimators = {
    "DummyRegressor (mediana)": DummyRegressor(strategy="median")
}
candidate_cv_scores = {"DummyRegressor (mediana)": baseline_cv_rmse}

cv_results.append(
    {
        "Modelo": "DummyRegressor (mediana)",
        "Abordagem": "Baseline",
        "RMSE médio CV": baseline_cv_rmse,
        "Desvio padrão": baseline_scores.std(),
    }
)

for name, model in base_models.items():
    print(f"Avaliando {name}...")
    metrics = evaluate_cv_model(model, X_train, y_train, cv)
    candidate_estimators[name] = model
    candidate_cv_scores[name] = metrics["RMSE médio"]
    cv_results.append(
        {
            "Modelo": name,
            "Abordagem": "Padrão",
            "RMSE médio CV": metrics["RMSE médio"],
            "Desvio padrão": metrics["Desvio padrão"],
        }
    )

cv_base_df = (
    pd.DataFrame(cv_results)
    .sort_values("RMSE médio CV")
    .reset_index(drop=True)
)

print("--- Comparação dos Modelos Base ---")
display(cv_base_df)


def objective_cv(estimator):
    """
    Avalia um estimador utilizando validação cruzada.
    """
    pipeline = create_model_pipeline(estimator, X_train)
    scores = cross_val_score(
        pipeline,
        X_train,
        y_train,
        cv=cv,
        scoring=SCORING,
        n_jobs=CV_N_JOBS,
    )
    return float(-scores.mean())


def objective_rf(trial):
    params = {
        "n_estimators": trial.suggest_int("n_estimators", 100, 400, step=50),
        "max_depth": trial.suggest_int("max_depth", 5, 40),
        "min_samples_split": trial.suggest_int("min_samples_split", 2, 20),
        "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 10),
        "max_features": trial.suggest_float("max_features", 0.4, 1.0),
    }
    model = RandomForestRegressor(
        random_state=RANDOM_STATE, n_jobs=-1, **params
    )
    return objective_cv(model)


print("Iniciando otimização do Random Forest...")
study_rf = optuna.create_study(
    direction="minimize", sampler=TPESampler(seed=RANDOM_STATE)
)
study_rf.optimize(objective_rf, n_trials=N_TRIALS)

print("\nMelhores parâmetros — Random Forest:")
display(pd.DataFrame([study_rf.best_params]))
print(f"Melhor RMSE CV: {study_rf.best_value:,.2f}")


def objective_gb(trial):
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
    model = GradientBoostingRegressor(random_state=RANDOM_STATE, **params)
    return objective_cv(model)


print("Iniciando otimização do Gradient Boosting...")
study_gb = optuna.create_study(
    direction="minimize", sampler=TPESampler(seed=RANDOM_STATE + 1)
)
study_gb.optimize(objective_gb, n_trials=N_TRIALS)

print("\nMelhores parâmetros — Gradient Boosting:")
display(pd.DataFrame([study_gb.best_params]))
print(f"Melhor RMSE CV: {study_gb.best_value:,.2f}")


def objective_knn(trial):
    params = {
        "n_neighbors": trial.suggest_int("n_neighbors", 3, 35),
        "weights": trial.suggest_categorical(
            "weights", ["uniform", "distance"]
        ),
        "p": trial.suggest_int("p", 1, 2),
    }
    model = KNeighborsRegressor(**params)
    return objective_cv(model)


print("Iniciando otimização do KNN...")
study_knn = optuna.create_study(
    direction="minimize", sampler=TPESampler(seed=RANDOM_STATE + 2)
)
study_knn.optimize(objective_knn, n_trials=N_TRIALS)

print("\nMelhores parâmetros — KNN:")
display(pd.DataFrame([study_knn.best_params]))
print(f"Melhor RMSE CV: {study_knn.best_value:,.2f}")

optimized_models = {
    "Random Forest (otimizado)": RandomForestRegressor(
        random_state=RANDOM_STATE, n_jobs=-1, **study_rf.best_params
    ),
    "Gradient Boosting (otimizado)": GradientBoostingRegressor(
        random_state=RANDOM_STATE, **study_gb.best_params
    ),
    "KNN (otimizado)": KNeighborsRegressor(**study_knn.best_params),
}

for name, model in optimized_models.items():
    print(f"Avaliando {name}...")
    metrics = evaluate_cv_model(model, X_train, y_train, cv)
    candidate_estimators[name] = model
    candidate_cv_scores[name] = metrics["RMSE médio"]
    cv_results.append(
        {
            "Modelo": name,
            "Abordagem": "Optuna",
            "RMSE médio CV": metrics["RMSE médio"],
            "Desvio padrão": metrics["Desvio padrão"],
        }
    )

cv_results_df = (
    pd.DataFrame(cv_results)
    .sort_values("RMSE médio CV")
    .reset_index(drop=True)
)

print("--- Resultados da Validação Cruzada ---")
display(
    cv_results_df.style.format(
        {"RMSE médio CV": "{:,.2f}", "Desvio padrão": "{:,.2f}"}
    )
)

plt.figure(figsize=(11, 6))
plt.barh(
    cv_results_df["Modelo"][::-1], cv_results_df["RMSE médio CV"][::-1]
)
plt.xlabel("RMSE médio na validação cruzada")
plt.ylabel("Modelo")
plt.title("Comparação de Modelos — K-Fold")
plt.tight_layout()
plt.show()

selected_model_name = min(candidate_cv_scores, key=candidate_cv_scores.get)
selected_model = candidate_estimators[selected_model_name]
selected_cv_rmse = candidate_cv_scores[selected_model_name]
final_pipeline = create_model_pipeline(selected_model, X_train)

print("--- Modelo Selecionado ---")
print(f"Modelo: {selected_model_name}")
print(f"RMSE médio CV: {selected_cv_rmse:,.2f}")


def calculate_regression_metrics(y_true, y_pred):
    """
    Calcula as principais métricas de regressão.
    """
    return {
        "RMSE": calculate_rmse(y_true, y_pred),
        "MAE": mean_absolute_error(y_true, y_pred),
        "R²": r2_score(y_true, y_pred),
    }


final_pipeline.fit(X_train, y_train)
y_pred = final_pipeline.predict(X_test)
final_metrics = calculate_regression_metrics(y_test, y_pred)

baseline_test_pipeline = create_model_pipeline(
    DummyRegressor(strategy="median"), X_train
)
baseline_test_pipeline.fit(X_train, y_train)
baseline_test_predictions = baseline_test_pipeline.predict(X_test)
baseline_test_metrics = calculate_regression_metrics(
    y_test, baseline_test_predictions
)

test_metrics_df = pd.DataFrame(
    [
        {"Modelo": "DummyRegressor (mediana)", **baseline_test_metrics},
        {"Modelo": selected_model_name, **final_metrics},
    ]
)

print("--- Avaliação Final ---")
display(
    test_metrics_df.style.format(
        {"RMSE": "{:,.2f}", "MAE": "{:,.2f}", "R²": "{:.4f}"}
    )
)
print(f"Melhor modelo selecionado: {selected_model_name}")
print(f"RMSE final: {final_metrics['RMSE']:,.2f}")
print(f"MAE final: {final_metrics['MAE']:,.2f}")
print(f"R² final: {final_metrics['R²']:.4f}")

residuals = y_test.to_numpy() - y_pred
predictions_df = pd.DataFrame(
    {
        "Real": y_test.to_numpy(),
        "Previsto": y_pred,
        "Residual": residuals,
    }
)
display(predictions_df.head(10))

plt.figure(figsize=(8, 6))
plt.scatter(y_test, y_pred, alpha=0.5)
min_value = min(y_test.min(), y_pred.min())
max_value = max(y_test.max(), y_pred.max())
plt.plot([min_value, max_value], [min_value, max_value], linestyle="--")
plt.xlabel("Preço real")
plt.ylabel("Preço previsto")
plt.title("Valores Reais vs. Previstos")
plt.tight_layout()
plt.show()

plt.figure(figsize=(9, 5))
plt.scatter(y_pred, residuals, alpha=0.5)
plt.axhline(y=0, linestyle="--")
plt.xlabel("Preço previsto")
plt.ylabel("Resíduo")
plt.title("Resíduos vs. Valores Previstos")
plt.tight_layout()
plt.show()

plt.figure(figsize=(9, 5))
plt.hist(residuals, bins=35, edgecolor="black", alpha=0.8)
plt.axvline(x=0, linestyle="--")
plt.xlabel("Resíduo")
plt.ylabel("Quantidade")
plt.title("Distribuição dos Resíduos")
plt.tight_layout()
plt.show()

permutation_df = pd.DataFrame()

if not isinstance(final_pipeline.named_steps["model"], DummyRegressor):
    permutation = permutation_importance(
        final_pipeline,
        X_test,
        y_test,
        scoring=SCORING,
        n_repeats=N_REPEATS_IMPORTANCE,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    permutation_df = (
        pd.DataFrame(
            {
                "Atributo": X_test.columns,
                "Importância média": permutation.importances_mean,
                "Desvio padrão": permutation.importances_std,
            }
        )
        .sort_values("Importância média", ascending=False)
        .reset_index(drop=True)
    )
    print("--- Importância por Permutação ---")
    display(permutation_df.head(TOP_FEATURES))
else:
    print(
        "O modelo selecionado é o DummyRegressor. "
        "A análise de importância por permutação não será realizada."
    )

if not permutation_df.empty:
    top_importances = permutation_df.head(TOP_FEATURES).sort_values(
        "Importância média"
    )
    plt.figure(figsize=(10, 7))
    plt.barh(
        top_importances["Atributo"],
        top_importances["Importância média"],
        xerr=top_importances["Desvio padrão"],
        alpha=0.8,
    )
    plt.xlabel("Aumento do erro RMSE após permutação")
    plt.ylabel("Atributo")
    plt.title("Permutation Importance — Principais Atributos")
    plt.tight_layout()
    plt.show()

if SAVE_ARTIFACTS:
    import joblib

    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        final_pipeline, ARTIFACT_DIR / "ames_housing_best_model.joblib"
    )
    cv_results_df.to_csv(
        ARTIFACT_DIR / "cross_validation_results.csv", index=False
    )
    test_metrics_df.to_csv(ARTIFACT_DIR / "test_metrics.csv", index=False)
    predictions_df.to_csv(
        ARTIFACT_DIR / "test_predictions.csv", index=False
    )

    if not permutation_df.empty:
        permutation_df.to_csv(
            ARTIFACT_DIR / "permutation_importance.csv", index=False
        )

    if not outlier_comparison_df.empty:
        outlier_comparison_df.to_csv(
            ARTIFACT_DIR / "outlier_sensitivity.csv", index=False
        )

    experiment_config = {
        "dataset": DATASET_HANDLE,
        "dataset_file": str(csv_file_path),
        "target": TARGET,
        "random_state": RANDOM_STATE,
        "test_size": TEST_SIZE,
        "cross_validation_splits": N_SPLITS,
        "optuna_trials_per_model": N_TRIALS,
        "scoring": SCORING,
        "selected_model": selected_model_name,
        "selected_model_cv_rmse": float(selected_cv_rmse),
        "test_metrics": {
            key: float(value) for key, value in final_metrics.items()
        },
        "outlier_analysis": {
            "attribute": "Gr Liv Area",
            "threshold": GR_LIV_AREA_THRESHOLD,
            "automatic_filter_applied": False,
        },
    }

    with open(
        ARTIFACT_DIR / "experiment_config.json", "w", encoding="utf-8"
    ) as file:
        json.dump(experiment_config, file, ensure_ascii=False, indent=4)

    print("\n--- Artefatos salvos ---")
    for artifact in sorted(ARTIFACT_DIR.iterdir()):
        print(artifact.name)
else:
    print("Salvamento de artefatos desativado.")

print("=" * 60)
print("RESUMO DO EXPERIMENTO — AMES HOUSING")
print("=" * 60)
print(f"\nDataset: {DATASET_HANDLE}")
print(f"Variável-alvo: {TARGET}")
print(f"\nRegistros utilizados: {len(df)}")
print(f"Treinamento: {len(X_train)}")
print(f"Teste: {len(X_test)}")
print(f"\nModelo selecionado: {selected_model_name}")
print(f"RMSE de validação cruzada: {selected_cv_rmse:,.2f}")
print("\nMétricas finais:")

for metric, value in final_metrics.items():
    if metric == "R²":
        print(f"{metric}: {value:.4f}")
    else:
        print(f"{metric}: {value:,.2f}")

print("\nA execução do experimento foi concluída.")
print("=" * 60)