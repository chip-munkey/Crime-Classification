from __future__ import annotations

import json
from pathlib import Path

import pandas as pd



def save_model_comparison(rows: list[dict], output_path: Path) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    df = df.sort_values(by="log_loss", ascending=True).reset_index(drop=True)
    df.to_csv(output_path, index=False)
    return df



def write_experiment_summary(data_summary: dict, eda_summary: dict, comparison_df: pd.DataFrame, output_path: Path) -> None:
    best_row = comparison_df.iloc[0].to_dict()
    lines = [
        "# 实验总结",
        "",
        "## 数据概况",
        f"- 训练集规模：{data_summary['train_shape']}",
        f"- 测试集规模：{data_summary['test_shape']}",
        f"- 犯罪类别数：{data_summary['category_count']}",
        f"- 训练集异常坐标数：{data_summary['invalid_geo_train']}",
        "",
        "## 可视化结论",
        f"- 案件最多的星期：{eda_summary['top_day_of_week']}",
        f"- 案件最多的警区：{eda_summary['top_district']}",
        f"- 生成图表数量：{eda_summary['figures_generated']}",
        "",
        "## 模型对比",
    ]
    for _, row in comparison_df.iterrows():
        lines.append(
            f"- {row['model_name']}: log_loss={row['log_loss']:.6f}, accuracy={row['accuracy']:.6f}, balanced_accuracy={row['balanced_accuracy']:.6f}, top_3_accuracy={row['top_3_accuracy']:.6f}"
        )
    lines.extend(
        [
            "",
            "## 推荐模型",
            f"- 推荐使用 `{best_row['model_name']}`，因为它在当前验证集上取得了最低的 log_loss={best_row['log_loss']:.6f}。",
        ]
    )
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")



def save_runtime_report(records: dict, output_path: Path) -> None:
    output_path.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
