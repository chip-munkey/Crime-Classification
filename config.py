from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Config:
    base_dir: Path = Path(__file__).resolve().parent
    train_path: Path = base_dir / "train.csv"
    test_path: Path = base_dir / "test.csv"
    sample_submission_path: Path = base_dir / "sampleSubmission.csv"
    outputs_dir: Path = base_dir / "outputs"
    figures_dir: Path = outputs_dir / "figures"
    models_dir: Path = outputs_dir / "models"
    metrics_dir: Path = outputs_dir / "metrics"
    submissions_dir: Path = outputs_dir / "submissions"
    reports_dir: Path = outputs_dir / "reports"
    random_state: int = 42
    test_size: float = 0.2
    top_categories: int = 8
    logistic_max_iter: int = 300
    logistic_n_jobs: int = -1

    def ensure_output_dirs(self) -> None:
        for path in [
            self.outputs_dir,
            self.figures_dir,
            self.models_dir,
            self.metrics_dir,
            self.submissions_dir,
            self.reports_dir,
        ]:
            path.mkdir(parents=True, exist_ok=True)


CONFIG = Config()
