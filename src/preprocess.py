"""Dataset loading and leakage-safe preprocessing."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "StudentPerformanceFactors.csv"
TARGET_COLUMN = "Exam_Score"
PASS_MARK = 65

NUMERIC_FEATURES = [
    "Hours_Studied",
    "Attendance",
    "Sleep_Hours",
    "Previous_Scores",
    "Tutoring_Sessions",
    "Physical_Activity",
]

CATEGORICAL_FEATURES = [
    "Parental_Involvement",
    "Access_to_Resources",
    "Extracurricular_Activities",
    "Motivation_Level",
    "Internet_Access",
    "Family_Income",
    "Teacher_Quality",
    "School_Type",
    "Peer_Influence",
    "Learning_Disabilities",
    "Parental_Education_Level",
    "Distance_from_Home",
    "Gender",
]

EXPECTED_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES + [TARGET_COLUMN]


def load_data(data_path: Path = DEFAULT_DATA_PATH) -> pd.DataFrame:
    """Load the CSV and validate its expected columns."""
    if not data_path.exists():
        raise FileNotFoundError(f"Could not find the dataset at {data_path}")

    data = pd.read_csv(data_path)
    missing_columns = sorted(set(EXPECTED_COLUMNS) - set(data.columns))
    if missing_columns:
        raise ValueError(f"Dataset is missing columns: {missing_columns}")
    return data


def split_features_target(
    data: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.Series]:
    """Return input features and the numeric exam-score target."""
    X = data[NUMERIC_FEATURES + CATEGORICAL_FEATURES].copy()
    y = data[TARGET_COLUMN].copy()
    return X, y


def build_categorical_preprocessor() -> Pipeline:
    """Fill missing categories, then one-hot encode them."""
    return Pipeline(
        steps=[
            ("fill_missing", SimpleImputer(strategy="most_frequent")),
            ("encode", OneHotEncoder(handle_unknown="ignore")),
        ]
    )


def build_regression_preprocessor() -> ColumnTransformer:
    """Keep numeric inputs unchanged and process categorical inputs."""
    return ColumnTransformer(
        transformers=[
            ("numeric", "passthrough", NUMERIC_FEATURES),
            (
                "categorical",
                build_categorical_preprocessor(),
                CATEGORICAL_FEATURES,
            ),
        ]
    )


def build_classification_preprocessor() -> ColumnTransformer:
    """Scale numeric inputs and process categorical inputs."""
    return ColumnTransformer(
        transformers=[
            ("numeric", StandardScaler(), NUMERIC_FEATURES),
            (
                "categorical",
                build_categorical_preprocessor(),
                CATEGORICAL_FEATURES,
            ),
        ]
    )

