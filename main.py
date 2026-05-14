from __future__ import annotations

import argparse
import time
from pathlib import Path

from config import CONFIG
from src.data_io import (
    build_data_summary,
    load_sample_submission,
    load_test_data,
    load_train_data,
    save_data_summary,
    validate_test_data,
    validate_train_data,
)
from src.eda import generate_eda, write_eda_summary
from src.evaluate import save_model_comparison, save_runtime_report, write_experiment_summary
from src.exporters import predict_submission, save_submission
from src.train import (
    fit_full_model,
    save_metrics,
    save_model,
    train_logistic_regression,
    train_multinomial_nb,
    train_random_forest,
)


class CrimePipeline:
    def __init__(self):
        self.config = CONFIG
        self.config.ensure_output_dirs()

    def load_all(self):
        train_df = load_train_data(self.config.train_path)
        test_df = load_test_data(self.config.test_path)
        sample_submission_df = load_sample_submission(self.config.sample_submission_path)
        validate_train_data(train_df)
        validate_test_data(test_df)
        return train_df, test_df, sample_submission_df

    def check_data(self) -> dict:
        train_df, test_df, _ = self.load_all()
        summary = build_data_summary(train_df, test_df)
        save_data_summary(summary, self.config.reports_dir / "data_summary.json")
        return summary

    def eda(self) -> dict:
        train_df, test_df, _ = self.load_all()
        data_summary = build_data_summary(train_df, test_df)
        save_data_summary(data_summary, self.config.reports_dir / "data_summary.json")
        eda_summary = generate_eda(train_df, self.config.figures_dir, self.config.top_categories)
        write_eda_summary(eda_summary, self.config.reports_dir / "eda_summary.md")
        return eda_summary

    def compare_models(self, include_logistic: bool = False) -> list[dict]:
        train_df, _, _ = self.load_all()
        rows: list[dict] = []
        artifacts_nb = train_multinomial_nb(train_df, self.config)
        save_metrics(artifacts_nb.metrics, self.config.metrics_dir / "multinomial_nb_metrics.json")
        save_model(artifacts_nb, self.config.models_dir)
        rows.append({"model_name": artifacts_nb.model_name, **artifacts_nb.metrics})

        artifacts_rf = train_random_forest(train_df, self.config)
        save_metrics(artifacts_rf.metrics, self.config.metrics_dir / "random_forest_metrics.json")
        save_model(artifacts_rf, self.config.models_dir)
        rows.append({"model_name": artifacts_rf.model_name, **artifacts_rf.metrics})

        if include_logistic:
            artifacts_lr = train_logistic_regression(train_df, self.config)
            save_metrics(artifacts_lr.metrics, self.config.metrics_dir / "logistic_regression_metrics.json")
            save_model(artifacts_lr, self.config.models_dir)
            rows.append({"model_name": artifacts_lr.model_name, **artifacts_lr.metrics})

        save_model_comparison(rows, self.config.metrics_dir / "model_comparison.csv")
        return rows

    def predict(self, model_name: str) -> Path:
        train_df, test_df, sample_submission_df = self.load_all()
        artifacts = fit_full_model(train_df, model_name, self.config)
        save_model(artifacts, self.config.models_dir)
        submission_df = predict_submission(artifacts, test_df, sample_submission_df)
        output_path = self.config.submissions_dir / f"submission_{model_name}.csv"
        save_submission(submission_df, output_path)
        return output_path

    def run_all(self, include_logistic: bool = False, predict_best: bool = True) -> dict:
        started = time.perf_counter()
        train_df, test_df, _ = self.load_all()
        data_summary = build_data_summary(train_df, test_df)
        save_data_summary(data_summary, self.config.reports_dir / "data_summary.json")
        eda_summary = generate_eda(train_df, self.config.figures_dir, self.config.top_categories)
        write_eda_summary(eda_summary, self.config.reports_dir / "eda_summary.md")
        rows = self.compare_models(include_logistic=include_logistic)
        comparison_df = save_model_comparison(rows, self.config.metrics_dir / "model_comparison.csv")
        write_experiment_summary(
            data_summary,
            eda_summary,
            comparison_df,
            self.config.reports_dir / "experiment_summary.md",
        )
        result = {
            "data_summary": data_summary,
            "eda_summary": eda_summary,
            "comparison": rows,
        }
        if predict_best:
            best_model = comparison_df.iloc[0]["model_name"]
            submission_path = self.predict(best_model)
            result["best_model"] = best_model
            result["submission_path"] = str(submission_path)
        result["runtime_seconds"] = time.perf_counter() - started
        save_runtime_report(result, self.config.reports_dir / "runtime_report.json")
        return result



def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="旧金山犯罪案件分类项目")
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("check-data", help="检查数据文件和字段")
    subparsers.add_parser("eda", help="生成可视化分析图表")

    compare = subparsers.add_parser("compare-models", help="训练并比较多个模型")
    compare.add_argument("--include-logistic", action="store_true", help="额外训练逻辑回归")

    predict = subparsers.add_parser("predict", help="使用指定模型生成提交文件")
    predict.add_argument(
        "--model",
        choices=["multinomial_nb", "random_forest", "logistic_regression"],
        default="random_forest",
        help="指定生成提交文件的模型",
    )

    run_all = subparsers.add_parser("run-all", help="执行完整流程")
    run_all.add_argument("--include-logistic", action="store_true", help="额外训练逻辑回归")
    run_all.add_argument("--skip-predict", action="store_true", help="跳过最佳模型提交文件生成")
    return parser



def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    pipeline = CrimePipeline()

    if args.command == "check-data":
        print(pipeline.check_data())
    elif args.command == "eda":
        print(pipeline.eda())
    elif args.command == "compare-models":
        print(pipeline.compare_models(include_logistic=args.include_logistic))
    elif args.command == "predict":
        print(pipeline.predict(args.model))
    elif args.command == "run-all":
        print(pipeline.run_all(include_logistic=args.include_logistic, predict_best=not args.skip_predict))


if __name__ == "__main__":
    main()
