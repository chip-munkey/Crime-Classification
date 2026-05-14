from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, log_loss, top_k_accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder

from config import Config
from .features import build_features, build_logistic_preprocessor, build_nb_features, build_tree_preprocessor


@dataclass
class TrainArtifacts:
    model_name: str
    estimator: object
    label_encoder: LabelEncoder
    metrics: dict
    feature_mode: str



def _collect_metrics(y_true: np.ndarray, y_proba: np.ndarray, labels: np.ndarray, train_seconds: float, predict_seconds: float) -> dict:
    y_pred = labels[np.argmax(y_proba, axis=1)]
    return {
        "log_loss": float(log_loss(y_true, y_proba, labels=labels)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "top_3_accuracy": float(top_k_accuracy_score(y_true, y_proba, k=3, labels=labels)),
        "train_seconds": train_seconds,
        "predict_seconds": predict_seconds,
    }



def train_multinomial_nb(train_df: pd.DataFrame, config: Config) -> TrainArtifacts:
    X = build_nb_features(train_df)
    y = train_df["Category"].to_numpy()
    X_train, X_valid, y_train, y_valid = train_test_split(
        X,
        y,
        test_size=config.test_size,
        random_state=config.random_state,
        stratify=y,
    )
    estimator = MultinomialNB()
    start = time.perf_counter()
    estimator.fit(X_train, y_train)
    train_seconds = time.perf_counter() - start
    start = time.perf_counter()
    y_proba = estimator.predict_proba(X_valid)
    predict_seconds = time.perf_counter() - start
    metrics = _collect_metrics(y_valid, y_proba, estimator.classes_, train_seconds, predict_seconds)
    label_encoder = LabelEncoder().fit(estimator.classes_)
    return TrainArtifacts(
        model_name="multinomial_nb",
        estimator=estimator,
        label_encoder=label_encoder,
        metrics=metrics,
        feature_mode="nb",
    )



def train_logistic_regression(train_df: pd.DataFrame, config: Config) -> TrainArtifacts:
    X = build_features(train_df)
    y = train_df["Category"].to_numpy()
    X_train, X_valid, y_train, y_valid = train_test_split(
        X,
        y,
        test_size=config.test_size,
        random_state=config.random_state,
        stratify=y,
    )
    estimator = Pipeline(
        steps=[
            ("preprocessor", build_logistic_preprocessor()),
            (
                "model",
                LogisticRegression(
                    multi_class="multinomial",
                    solver="saga",
                    max_iter=config.logistic_max_iter,
                    n_jobs=config.logistic_n_jobs,
                    verbose=0,
                ),
            ),
        ]
    )
    start = time.perf_counter()
    estimator.fit(X_train, y_train)
    train_seconds = time.perf_counter() - start
    start = time.perf_counter()
    y_proba = estimator.predict_proba(X_valid)
    predict_seconds = time.perf_counter() - start
    classes = estimator.named_steps["model"].classes_
    metrics = _collect_metrics(y_valid, y_proba, classes, train_seconds, predict_seconds)
    label_encoder = LabelEncoder().fit(classes)
    return TrainArtifacts(
        model_name="logistic_regression",
        estimator=estimator,
        label_encoder=label_encoder,
        metrics=metrics,
        feature_mode="logistic",
    )



def train_random_forest(train_df: pd.DataFrame, config: Config) -> TrainArtifacts:
    X = build_features(train_df)
    y = train_df["Category"].to_numpy()
    X_train, X_valid, y_train, y_valid = train_test_split(
        X,
        y,
        test_size=config.test_size,
        random_state=config.random_state,
        stratify=y,
    )
    estimator = Pipeline(
        steps=[
            ("preprocessor", build_tree_preprocessor()),
            (
                "model",
                RandomForestClassifier(
                    n_estimators=240,
                    max_depth=None,
                    min_samples_leaf=2,
                    n_jobs=-1,
                    random_state=config.random_state,
                    verbose=0,
                ),
            ),
        ]
    )
    start = time.perf_counter()
    estimator.fit(X_train, y_train)
    train_seconds = time.perf_counter() - start
    start = time.perf_counter()
    y_proba = estimator.predict_proba(X_valid)
    predict_seconds = time.perf_counter() - start
    classes = estimator.named_steps["model"].classes_
    metrics = _collect_metrics(y_valid, y_proba, classes, train_seconds, predict_seconds)
    label_encoder = LabelEncoder().fit(classes)
    return TrainArtifacts(
        model_name="random_forest",
        estimator=estimator,
        label_encoder=label_encoder,
        metrics=metrics,
        feature_mode="tree",
    )



def fit_full_model(train_df: pd.DataFrame, model_name: str, config: Config) -> TrainArtifacts:
    if model_name == "multinomial_nb":
        X = build_nb_features(train_df)
        estimator = MultinomialNB()
        y = train_df["Category"].to_numpy()
        estimator.fit(X, y)
        label_encoder = LabelEncoder().fit(estimator.classes_)
        return TrainArtifacts(model_name, estimator, label_encoder, {}, "nb")
    if model_name == "logistic_regression":
        X = build_features(train_df)
        y = train_df["Category"].to_numpy()
        estimator = Pipeline(
            steps=[
                ("preprocessor", build_logistic_preprocessor()),
                (
                    "model",
                    LogisticRegression(
                        multi_class="multinomial",
                        solver="saga",
                        max_iter=config.logistic_max_iter,
                        n_jobs=config.logistic_n_jobs,
                        verbose=0,
                    ),
                ),
            ]
        )
        estimator.fit(X, y)
        label_encoder = LabelEncoder().fit(estimator.named_steps["model"].classes_)
        return TrainArtifacts(model_name, estimator, label_encoder, {}, "logistic")
    if model_name == "random_forest":
        X = build_features(train_df)
        y = train_df["Category"].to_numpy()
        estimator = Pipeline(
            steps=[
                ("preprocessor", build_tree_preprocessor()),
                (
                    "model",
                    RandomForestClassifier(
                        n_estimators=240,
                        max_depth=None,
                        min_samples_leaf=2,
                        n_jobs=-1,
                        random_state=config.random_state,
                        verbose=0,
                    ),
                ),
            ]
        )
        estimator.fit(X, y)
        label_encoder = LabelEncoder().fit(estimator.named_steps["model"].classes_)
        return TrainArtifacts(model_name, estimator, label_encoder, {}, "tree")
    raise ValueError(f"不支持的模型: {model_name}")



def save_metrics(metrics: dict, output_path: Path) -> None:
    output_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")



def save_model(artifacts: TrainArtifacts, models_dir: Path) -> Path:
    models_dir.mkdir(parents=True, exist_ok=True)
    model_path = models_dir / f"{artifacts.model_name}.joblib"
    joblib.dump(artifacts.estimator, model_path)
    classes_path = models_dir / f"{artifacts.model_name}_classes.json"
    classes_path.write_text(json.dumps(artifacts.label_encoder.classes_.tolist(), ensure_ascii=False, indent=2), encoding="utf-8")
    return model_path
