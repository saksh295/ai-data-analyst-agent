"""Automated exploratory data analysis and rule-based insight generation (all numbers computed)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from data_processing.preprocessing import (
    categorical_columns, datetime_columns, find_column, guess_category_column, guess_date_column,
    guess_measure_column, numeric_columns,
)
from tools.base import fmt_num
from tools.correlation_tools import correlation_matrix, strong_pairs
from tools.outlier_tools import outlier_counts
from utils.logger import get_logger

logger = get_logger("eda")


def dataset_overview(df: pd.DataFrame) -> dict:
    cells = int(df.shape[0] * df.shape[1])
    missing = int(df.isna().sum().sum())
    return {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "memory_mb": round(float(df.memory_usage(deep=True).sum()) / 1024 / 1024, 3),
        "numeric_columns": len(numeric_columns(df)),
        "categorical_columns": len(categorical_columns(df)),
        "datetime_columns": len(datetime_columns(df)),
        "missing_cells": missing,
        "missing_pct": round(100 * missing / cells, 2) if cells else 0.0,
        "duplicate_rows": int(df.duplicated().sum()),
    }


def column_info(df: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({
        "column": df.columns,
        "dtype": [str(t) for t in df.dtypes],
        "non_null": df.notna().sum().values,
        "missing": df.isna().sum().values,
        "missing_pct": (100 * df.isna().mean()).round(2).values,
        "unique": [int(df[c].nunique(dropna=True)) for c in df.columns],
    })


def missing_summary(df: pd.DataFrame) -> pd.DataFrame:
    info = column_info(df)[["column", "missing", "missing_pct"]]
    return info[info["missing"] > 0].sort_values("missing", ascending=False).reset_index(drop=True)


def descriptive_stats(df: pd.DataFrame, columns: list[str] | None = None) -> pd.DataFrame:
    cols = [find_column(df, c, "numeric") for c in columns] if columns else numeric_columns(df)
    rows = []
    for col in cols:
        s = df[col].dropna()
        rows.append({
            "column": col, "count": int(s.count()), "mean": s.mean(), "median": s.median(),
            "std": s.std(), "min": s.min(), "q1": s.quantile(0.25), "q3": s.quantile(0.75),
            "max": s.max(), "skew": s.skew() if len(s) > 2 else np.nan,
        })
    return pd.DataFrame(rows).round(3)


def categorical_summary(df: pd.DataFrame, top: int = 5) -> pd.DataFrame:
    rows = []
    for col in categorical_columns(df):
        counts = df[col].value_counts(dropna=True)
        rows.append({
            "column": col, "unique": int(df[col].nunique(dropna=True)),
            "most_common": str(counts.index[0]) if len(counts) else "n/a",
            "most_common_count": int(counts.iloc[0]) if len(counts) else 0,
            "top_values": ", ".join(f"{k} ({v})" for k, v in counts.head(top).items()),
        })
    return pd.DataFrame(rows)


def duplicate_info(df: pd.DataFrame) -> dict:
    mask = df.duplicated(keep="first")
    return {"count": int(mask.sum()), "pct": round(100 * mask.mean(), 2) if len(df) else 0.0,
            "examples": df[df.duplicated(keep=False)].head(20)}


def distribution_analysis(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for col in numeric_columns(df):
        s = df[col].dropna()
        if len(s) < 3 or s.nunique() < 2:
            continue
        skew = float(stats.skew(s))
        if skew > 1:
            shape = "strongly right-skewed"
        elif skew > 0.5:
            shape = "moderately right-skewed"
        elif skew < -1:
            shape = "strongly left-skewed"
        elif skew < -0.5:
            shape = "moderately left-skewed"
        else:
            shape = "approximately symmetric"
        rows.append({"column": col, "skewness": round(skew, 3),
                     "kurtosis": round(float(stats.kurtosis(s)), 3), "shape": shape})
    return pd.DataFrame(rows, columns=["column", "skewness", "kurtosis", "shape"])


def run_eda(df: pd.DataFrame) -> dict:
    """Everything the EDA dashboard needs, computed in one call."""
    numeric = numeric_columns(df)
    corr = correlation_matrix(df) if len(numeric) >= 2 else None
    return {
        "overview": dataset_overview(df),
        "column_info": column_info(df),
        "missing": missing_summary(df),
        "descriptive": descriptive_stats(df) if numeric else pd.DataFrame(),
        "categorical": categorical_summary(df),
        "duplicates": duplicate_info(df),
        "distributions": distribution_analysis(df),
        "correlation": corr,
        "strong_correlations": strong_pairs(corr, 0.5) if corr is not None else pd.DataFrame(),
        "outliers": outlier_counts(df),
    }


def _period_means(df: pd.DataFrame, date_col: str, measure: str) -> pd.Series:
    periods = df[date_col].dropna().dt.to_period("M")
    return df.loc[periods.index].groupby(periods)[measure].sum()


def generate_insights(df: pd.DataFrame) -> list[str]:
    """Plain-language findings. Every statement is derived from an actual calculation.

    Wording is deliberately observational: no causes are claimed.
    """
    insights: list[str] = []
    ov = dataset_overview(df)
    insights.append(f"The dataset has {ov['rows']:,} rows and {ov['columns']} columns "
                    f"({ov['numeric_columns']} numeric, {ov['categorical_columns']} categorical, "
                    f"{ov['datetime_columns']} date/time).")

    missing = missing_summary(df)
    if missing.empty:
        insights.append("No missing values were found.")
    else:
        worst = missing.iloc[0]
        insights.append(f"{ov['missing_cells']:,} cells ({ov['missing_pct']}%) are missing. The most affected column is "
                        f"'{worst['column']}' with {int(worst['missing']):,} missing values ({worst['missing_pct']}%).")
    if ov["duplicate_rows"]:
        insights.append(f"{ov['duplicate_rows']:,} fully duplicated rows were detected; consider removing them before analysis.")

    measure, category, date_col = guess_measure_column(df), guess_category_column(df), guess_date_column(df)
    if measure and category:
        grouped = df.groupby(category)[measure].sum().sort_values(ascending=False)
        total = grouped.sum()
        if len(grouped) >= 2 and total:
            top, bottom = grouped.index[0], grouped.index[-1]
            insights.append(f"By total '{measure}', the highest '{category}' is {top} ({fmt_num(grouped.iloc[0])}, "
                            f"{100 * grouped.iloc[0] / total:.1f}% of the total) and the lowest is {bottom} "
                            f"({fmt_num(grouped.iloc[-1])}).")
    if measure and date_col:
        try:
            monthly = _period_means(df, date_col, measure)
            if len(monthly) >= 4:
                half = len(monthly) // 2
                first, second = monthly.iloc[:half].mean(), monthly.iloc[-half:].mean()
                if first:
                    change = 100 * (second - first) / abs(first)
                    direction = "higher" if change >= 0 else "lower"
                    insights.append(f"Average monthly '{measure}' in the later half of the period is {abs(change):.1f}% "
                                    f"{direction} than in the earlier half ({fmt_num(second)} vs {fmt_num(first)}).")
                insights.append(f"The peak month for '{measure}' is {monthly.idxmax()} ({fmt_num(monthly.max())}) and the "
                                f"lowest is {monthly.idxmin()} ({fmt_num(monthly.min())}).")
        except Exception as exc:  # insights must never crash the dashboard
            logger.warning("Trend insight skipped: %s", exc)

    try:
        corr = correlation_matrix(df)
        pairs = strong_pairs(corr, 0.7)
        for row in pairs.head(3).itertuples():
            insights.append(f"'{row.column_a}' and '{row.column_b}' are strongly correlated (r = {row.correlation:+.2f}). "
                            "This shows they move together, not that one causes the other.")
    except Exception:
        pass

    outliers = outlier_counts(df)
    flagged = outliers[outliers["outliers"] > 0].sort_values("outlier_pct", ascending=False)
    if not flagged.empty:
        top = flagged.iloc[0]
        insights.append(f"'{top['column']}' has {int(top['outliers'])} outliers by the IQR rule ({top['outlier_pct']}% of values); "
                        "they may be genuine extreme cases or data-entry errors.")
    skewed = distribution_analysis(df)
    skewed = skewed[skewed["shape"].str.contains("strongly")]
    if not skewed.empty:
        r = skewed.iloc[0]
        insights.append(f"'{r['column']}' is {r['shape']} (skewness {r['skewness']}), so the median may describe a typical value better than the mean.")
    return insights
