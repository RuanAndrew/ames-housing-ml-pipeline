from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_ROOT / ".env")

@dataclass(frozen=True)
class Settings:
    random_state: int = int(os.getenv("RANDOM_STATE", "42"))
    dataset_handle: str = os.getenv(
        "DATASET_HANDLE", "shashanknecrothapa/ames-housing-dataset"
    )
    csv_filename: str | None = os.getenv("CSV_FILENAME") or None
    target: str = os.getenv("AMES_TARGET", "SalePrice")
    test_size: float = float(os.getenv("TEST_SIZE", "0.20"))
    n_splits: int = int(os.getenv("N_SPLITS", "5"))
    n_trials: int = int(os.getenv("N_TRIALS", "50"))
    cv_n_jobs: int = int(os.getenv("CV_N_JOBS", "1"))
    run_outlier_sensitivity: bool = (
        os.getenv("RUN_OUTLIER_SENSITIVITY", "true").lower() == "true"
    )
    gr_liv_area_threshold: int = int(os.getenv("GR_LIV_AREA_THRESHOLD", "4000"))
    n_repeats_importance: int = int(os.getenv("N_REPEATS_IMPORTANCE", "10"))
    top_features: int = int(os.getenv("TOP_FEATURES", "15"))
    scoring: str = os.getenv("SCORING", "neg_root_mean_squared_error")
    database_url: str = os.getenv(
        "DATABASE_URL",
        "postgresql+psycopg://postgres:postgres@localhost:5432/ames_housing",
    )
    artifacts_dir: Path = Path(
        os.getenv("ARTIFACTS_DIR", str(PROJECT_ROOT / "artifacts"))
    )
    raw_data_dir: Path = Path(
        os.getenv("RAW_DATA_DIR", str(PROJECT_ROOT / "data" / "raw"))
    )
    sql_dir: Path = Path(os.getenv("SQL_DIR", str(PROJECT_ROOT / "sql")))

settings = Settings()
