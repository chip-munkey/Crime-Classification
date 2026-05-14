from __future__ import annotations

import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from .features import build_features



def _save_current_figure(output_path: Path) -> None:
    plt.tight_layout()
    plt.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close()



def generate_eda(train_df: pd.DataFrame, figures_dir: Path, top_categories: int) -> dict:
    figures_dir.mkdir(parents=True, exist_ok=True)
    feature_df = build_features(train_df)
    derived_columns = [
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
    work_df = train_df.copy().reset_index(drop=True)
    work_df = pd.concat([work_df, feature_df[derived_columns].reset_index(drop=True)], axis=1)

    category_counts = work_df["Category"].value_counts()
    top_names = category_counts.head(top_categories).index.tolist()

    category_counts.head(20).sort_values().plot(kind="barh", figsize=(10, 7), color="#4C72B0")
    plt.title("Top 20 Crime Categories")
    plt.xlabel("Count")
    _save_current_figure(figures_dir / "category_distribution.png")

    work_df["DayOfWeek"].value_counts().reindex(
        ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    ).plot(kind="bar", figsize=(8, 5), color="#55A868")
    plt.title("Crimes by Day of Week")
    plt.ylabel("Count")
    _save_current_figure(figures_dir / "dayofweek_distribution.png")

    work_df["PdDistrict"].value_counts().sort_values().plot(kind="barh", figsize=(9, 5), color="#C44E52")
    plt.title("Crimes by Police District")
    plt.xlabel("Count")
    _save_current_figure(figures_dir / "district_distribution.png")

    work_df.groupby("year").size().plot(kind="line", marker="o", figsize=(8, 5), color="#8172B3")
    plt.title("Crimes by Year")
    plt.ylabel("Count")
    _save_current_figure(figures_dir / "crime_by_year.png")

    month_profile = (
        work_df[work_df["Category"].isin(top_names)]
        .groupby(["month", "Category"])
        .size()
        .unstack(fill_value=0)
    )
    month_profile = month_profile.div(month_profile.sum(axis=0), axis=1)
    month_profile.plot(figsize=(10, 6))
    plt.title("Top Categories by Month")
    plt.ylabel("Normalized Count")
    _save_current_figure(figures_dir / "top_categories_by_month.png")

    hour_profile = (
        work_df[work_df["Category"].isin(top_names)]
        .groupby(["hour", "Category"])
        .size()
        .unstack(fill_value=0)
    )
    hour_profile = hour_profile.div(hour_profile.sum(axis=0), axis=1)
    hour_profile.plot(figsize=(10, 6))
    plt.title("Top Categories by Hour")
    plt.ylabel("Normalized Count")
    _save_current_figure(figures_dir / "top_categories_by_hour.png")

    day_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    day_profile = (
        work_df[work_df["Category"].isin(top_names)]
        .groupby(["DayOfWeek", "Category"])
        .size()
        .unstack(fill_value=0)
        .reindex(day_order)
    )
    day_profile = day_profile.div(day_profile.sum(axis=0), axis=1)
    day_profile.plot(figsize=(10, 6))
    plt.title("Top Categories by Day of Week")
    plt.ylabel("Normalized Count")
    _save_current_figure(figures_dir / "top_categories_by_dayofweek.png")

    block_counts = work_df["block"].value_counts().sort_index()
    block_counts.index = ["No Block", "Block"]
    block_counts.plot(kind="bar", figsize=(6, 4), color="#64B5CD")
    plt.title("Address Contains Block")
    plt.ylabel("Count")
    _save_current_figure(figures_dir / "address_block_distribution.png")

    geo_sample = work_df.sample(n=min(50000, len(work_df)), random_state=42)
    plt.figure(figsize=(8, 6))
    plt.scatter(geo_sample["X"], geo_sample["Y"], s=1, alpha=0.35, color="#4C72B0")
    plt.title("Raw Geo Scatter")
    plt.xlabel("Longitude")
    plt.ylabel("Latitude")
    _save_current_figure(figures_dir / "geo_scatter_raw.png")

    cleaned_geo = geo_sample[geo_sample["geo_is_valid"] == 1]
    plt.figure(figsize=(8, 6))
    plt.scatter(cleaned_geo["X"], cleaned_geo["Y"], s=1, alpha=0.35, color="#55A868")
    plt.title("Cleaned Geo Scatter")
    plt.xlabel("Longitude")
    plt.ylabel("Latitude")
    _save_current_figure(figures_dir / "geo_scatter_cleaned.png")

    plt.figure(figsize=(8, 6))
    plt.hist2d(cleaned_geo["X"], cleaned_geo["Y"], bins=80, cmap="magma")
    plt.colorbar(label="Count")
    plt.title("Geo Heatmap")
    plt.xlabel("Longitude")
    plt.ylabel("Latitude")
    _save_current_figure(figures_dir / "geo_heatmap.png")

    missing = work_df.isnull().sum()
    missing = missing[missing > 0]
    plt.figure(figsize=(8, 4))
    if missing.empty:
        plt.bar(["no_missing"], [0], color="#4C72B0")
        plt.ylabel("Missing Count")
    else:
        missing.sort_values().plot(kind="barh", color="#C44E52")
        plt.xlabel("Missing Count")
    plt.title("Missing Values")
    _save_current_figure(figures_dir / "missing_values.png")

    return {
        "top_categories": category_counts.head(10).to_dict(),
        "top_day_of_week": work_df["DayOfWeek"].value_counts().idxmax(),
        "top_district": work_df["PdDistrict"].value_counts().idxmax(),
        "invalid_geo_count": int((work_df["geo_is_valid"] == 0).sum()),
        "year_range": [int(work_df["year"].min()), int(work_df["year"].max())],
        "figures_generated": 11,
    }



def write_eda_summary(summary: dict, output_path: Path) -> None:
    lines = [
        "# 可视化分析摘要",
        "",
        f"- 样本中高频犯罪类型前 10 名：{summary['top_categories']}",
        f"- 案件最多的星期：{summary['top_day_of_week']}",
        f"- 案件最多的警区：{summary['top_district']}",
        f"- 检测到的异常地理坐标数量：{summary['invalid_geo_count']}",
        f"- 数据年份范围：{summary['year_range'][0]} - {summary['year_range'][1]}",
        f"- 已生成图表数量：{summary['figures_generated']}",
    ]
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
