from __future__ import annotations

from pathlib import Path

import pandas as pd

from .features import build_features, build_nb_features
from .train import TrainArtifacts



def predict_submission(artifacts: TrainArtifacts, test_df: pd.DataFrame, sample_submission_df: pd.DataFrame) -> pd.DataFrame:
    if artifacts.feature_mode == "nb":
        X_test = build_nb_features(test_df)
    else:
        X_test = build_features(test_df)

    probabilities = artifacts.estimator.predict_proba(X_test)
    class_columns = sample_submission_df.columns.tolist()[1:]
    submission = pd.DataFrame(probabilities, columns=artifacts.label_encoder.classes_)
    submission = submission.reindex(columns=class_columns, fill_value=0.0)
    submission.insert(0, "Id", test_df["Id"].to_numpy())
    return submission



def save_submission(submission_df: pd.DataFrame, output_path: Path) -> None:
    submission_df.to_csv(output_path, index=False)
