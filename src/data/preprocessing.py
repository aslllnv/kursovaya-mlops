from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA_PATH = Path("data/raw/bank-additional-full.csv")
TARGET = "y"
RANDOM_STATE = 42


NUMERIC_FEATURES = [
    "age",
    "campaign",
    "previous",
    "emp.var.rate",
    "cons.price.idx",
    "cons.conf.idx",
    "euribor3m",
    "nr.employed",
    "pdays",
]

CATEGORICAL_FEATURES = [
    "job",
    "marital",
    "education",
    "default",
    "housing",
    "loan",
    "contact",
    "month",
    "day_of_week",
    "poutcome",
]


def load_data(path: Path = DATA_PATH) -> pd.DataFrame:
    """Load the original Bank Marketing dataset."""
    return pd.read_csv(path, sep=";")


def prepare_features(df: pd.DataFrame):
    """Prepare features and target for modeling."""
    df = df.copy()

    # Remove duration to prevent data leakage.
    df = df.drop(columns=["duration"])

    # Convert the special pdays value 999 into a missing value.
    df["pdays"] = df["pdays"].replace(999, float("nan"))

    # Add a feature indicating whether the client was previously contacted.
    df["previously_contacted"] = df["pdays"].notna().astype(int)

    X = df.drop(columns=[TARGET])
    y = df[TARGET].map({"no": 0, "yes": 1})

    return X, y


def split_data(
    X,
    y,
    test_size: float = 0.2,
    validation_size: float = 0.2,
    random_state: int = RANDOM_STATE,
):
    """Разделяет данные на обучающую, валидационную и тестовую выборки."""

    temp_size = test_size + validation_size

    X_train, X_temp, y_train, y_temp = train_test_split(
        X,
        y,
        test_size=temp_size,
        stratify=y,
        random_state=random_state,
    )

    X_val, X_test, y_val, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=test_size / temp_size,
        stratify=y_temp,
        random_state=random_state,
    )

    return X_train, X_val, X_test, y_train, y_val, y_test


BINARY_FEATURES = ["previously_contacted"]


def create_preprocessor(scale_numeric: bool = True):
    """Create a preprocessing pipeline for model features."""

    numeric_steps = [
        ("imputer", SimpleImputer(strategy="median")),
    ]

    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))

    numeric_pipeline = Pipeline(steps=numeric_steps)

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore"),
            ),
        ]
    )

    transformers = [
        ("numeric", numeric_pipeline, NUMERIC_FEATURES),
        ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
        ("binary", "passthrough", BINARY_FEATURES),
    ]

    return ColumnTransformer(transformers=transformers)


if __name__ == "__main__":
    df = load_data()
    X, y = prepare_features(df)

    X_train, X_val, X_test, y_train, y_val, y_test = split_data(X, y)

    print("Data splitting completed.")
    print(f"Train: {X_train.shape}, {y_train.shape}")
    print(f"Validation: {X_val.shape}, {y_val.shape}")
    print(f"Test: {X_test.shape}, {y_test.shape}")
    print(f"Features: {X.shape[1]}")
    print(f"Target distribution:\n{y.value_counts(normalize=True).round(3)}")
