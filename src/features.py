from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, OrdinalEncoder

USED_COLUMNS = [
    "DayOfWeek",
    "PdDistrict",
    "X",
    "Y",
    "Address",
    "Dates",
]

NUMERIC_FEATURES = [
    "X",
    "Y",
    "n_days",
    "day",
    "month",
    "year",
    "hour",
    "minute",
    "block",
    "is_intersection",
    "geo_is_valid",
    "x_minus_y",
    "x_plus_y",
]

CATEGORICAL_FEATURES = [
    "DayOfWeek",
    "PdDistrict",
]

NB_FEATURES = [
    "year",
    "month",
    "day",
    "hour",
    "DayOfWeek",
    "PdDistrict",
]



def _clip_geo(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    valid_x = df["X"].between(-123.0, -122.0)
    valid_y = df["Y"].between(37.0, 38.0)
    df["geo_is_valid"] = (valid_x & valid_y).astype(int)
    df.loc[~valid_x, "X"] = np.nan
    df.loc[~valid_y, "Y"] = np.nan
    return df



def build_features(df: pd.DataFrame) -> pd.DataFrame:
    feature_df = df[USED_COLUMNS].copy()
    feature_df = _clip_geo(feature_df)

    dates = feature_df["Dates"]
    base_date = dates.min().normalize()
    feature_df["n_days"] = (dates.dt.normalize() - base_date).dt.days
    feature_df["day"] = dates.dt.day
    feature_df["month"] = dates.dt.month
    feature_df["year"] = dates.dt.year
    feature_df["hour"] = dates.dt.hour
    feature_df["minute"] = dates.dt.minute
    feature_df["block"] = feature_df["Address"].str.contains("block", case=False, na=False).astype(int)
    feature_df["is_intersection"] = feature_df["Address"].str.contains("/", regex=False, na=False).astype(int)
    feature_df["x_minus_y"] = feature_df["X"] - feature_df["Y"]
    feature_df["x_plus_y"] = feature_df["X"] + feature_df["Y"]
    feature_df = feature_df.drop(columns=["Address", "Dates"])
    return feature_df



def build_nb_features(df: pd.DataFrame) -> pd.DataFrame:
    feature_df = build_features(df)
    base = feature_df[NB_FEATURES].copy()
    categorical = pd.get_dummies(base[["DayOfWeek", "PdDistrict"]], dtype=int)
    numeric = base[["year", "month", "day", "hour"]].reset_index(drop=True)
    return pd.concat([numeric, categorical.reset_index(drop=True)], axis=1)



def build_tree_preprocessor() -> ColumnTransformer:
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
        ]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
            ),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_transformer, NUMERIC_FEATURES),
            ("categorical", categorical_transformer, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )



def build_logistic_preprocessor() -> ColumnTransformer:
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", MinMaxScaler()),
        ]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=True)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_transformer, NUMERIC_FEATURES),
            ("categorical", categorical_transformer, CATEGORICAL_FEATURES),
        ]
    )
