from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

REQUIRED_TRAIN_COLUMNS = [
    "Dates",
    "Category",
    "Descript",
    "DayOfWeek",
    "PdDistrict",
    "Resolution",
    "Address",
    "X",
    "Y",
]

REQUIRED_TEST_COLUMNS = [
    "Id",
    "Dates",
    "DayOfWeek",
    "PdDistrict",
    "Address",
    "X",
    "Y",
]


class DataValidationError(RuntimeError):
    pass



def load_train_data(train_path: Path) -> pd.DataFrame:
    return pd.read_csv(train_path, parse_dates=["Dates"])



def load_test_data(test_path: Path) -> pd.DataFrame:
    return pd.read_csv(test_path, parse_dates=["Dates"])



def load_sample_submission(sample_submission_path: Path) -> pd.DataFrame:
    return pd.read_csv(sample_submission_path)



def _missing_columns(df: pd.DataFrame, required_columns: list[str]) -> list[str]:
    return [column for column in required_columns if column not in df.columns]



def validate_train_data(df: pd.DataFrame) -> None:
    missing = _missing_columns(df, REQUIRED_TRAIN_COLUMNS)
    if missing:
        raise DataValidationError(f"train.csv 缺少字段: {missing}")



def validate_test_data(df: pd.DataFrame) -> None:
    missing = _missing_columns(df, REQUIRED_TEST_COLUMNS)
    if missing:
        raise DataValidationError(f"test.csv 缺少字段: {missing}")



def build_data_summary(train_df: pd.DataFrame, test_df: pd.DataFrame) -> dict:
    invalid_geo_train = int(((train_df["Y"] > 50) | (train_df["Y"] < 30)).sum())
    invalid_geo_test = int(((test_df["Y"] > 50) | (test_df["Y"] < 30)).sum())
    summary = {
        "train_shape": list(train_df.shape),
        "test_shape": list(test_df.shape),
        "train_missing": train_df.isnull().sum().to_dict(),
        "test_missing": test_df.isnull().sum().to_dict(),
        "train_duplicate_rows": int(train_df.duplicated().sum()),
        "test_duplicate_rows": int(test_df.duplicated().sum()),
        "category_count": int(train_df["Category"].nunique()),
        "top_categories": train_df["Category"].value_counts().head(10).to_dict(),
        "invalid_geo_train": invalid_geo_train,
        "invalid_geo_test": invalid_geo_test,
        "date_range": {
            "train_min": train_df["Dates"].min().isoformat(),
            "train_max": train_df["Dates"].max().isoformat(),
            "test_min": test_df["Dates"].min().isoformat(),
            "test_max": test_df["Dates"].max().isoformat(),
        },
    }
    return summary



def save_data_summary(summary: dict, output_path: Path) -> None:
    output_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
