from dataclasses import dataclass

import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

FEATURE_COLUMNS = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
TARGET_COLUMN = "label"


@dataclass
class PreparedData:
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    label_encoder: LabelEncoder
    scaler: StandardScaler


def load_and_prepare(csv_path: str, test_size: float = 0.2, random_state: int = 42) -> PreparedData:
    df = pd.read_csv(csv_path)

    # Basic data quality checks — fail loudly rather than silently training on bad data
    missing = df[FEATURE_COLUMNS + [TARGET_COLUMN]].isnull().sum()
    if missing.any():
        raise ValueError(f"Missing values detected:\n{missing[missing > 0]}")

    X = df[FEATURE_COLUMNS].copy()
    y_raw = df[TARGET_COLUMN].copy()

    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(y_raw)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = pd.DataFrame(
        scaler.fit_transform(X_train), columns=FEATURE_COLUMNS, index=X_train.index
    )
    X_test_scaled = pd.DataFrame(
        scaler.transform(X_test), columns=FEATURE_COLUMNS, index=X_test.index
    )

    return PreparedData(X_train_scaled, X_test_scaled, y_train, y_test, label_encoder, scaler)


def save_preprocessing_artifacts(data: PreparedData, output_dir: str) -> None:
    joblib.dump(data.label_encoder, f"{output_dir}/label_encoder.pkl")
    joblib.dump(data.scaler, f"{output_dir}/scaler.pkl")