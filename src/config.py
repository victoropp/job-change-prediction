"""Project-level configuration and shared constants."""

from pathlib import Path
from typing import List

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
DEPLOYMENT_DIR = PROJECT_ROOT / "deployment"

TARGET = "target"

# Columns in the raw Kaggle HR Analytics dataset
RAW_COLUMNS: List[str] = [
    "enrollee_id",
    "city",
    "city_development_index",
    "gender",
    "relevent_experience",
    "enrolled_university",
    "education_level",
    "major_discipline",
    "experience",
    "company_size",
    "company_type",
    "last_new_job",
    "training_hours",
    TARGET,
]

CATEGORICAL_FEATURES: List[str] = [
    "city",
    "gender",
    "relevent_experience",
    "enrolled_university",
    "education_level",
    "major_discipline",
    "company_type",
]

ORDINAL_FEATURES: List[str] = [
    "experience",
    "company_size",
    "last_new_job",
]

NUMERIC_FEATURES: List[str] = [
    "city_development_index",
    "training_hours",
]

ENGINEERED_NUMERIC: List[str] = [
    "experience_years",
    "company_size_bucket",
    "last_new_job_int",
]

RANDOM_STATE = 42
TEST_SIZE = 0.2
MODEL_FILENAME = "best_model.joblib"
METRICS_FILENAME = "metrics.json"
