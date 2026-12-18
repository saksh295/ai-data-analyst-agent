"""Outlier detection: IQR, z-score (SciPy) and Isolation Forest (scikit-learn)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import IsolationForest

from data_processing.preprocessing import find_column, numeric_columns
from tools.base import ToolError, ToolResult
from utils.validators import require_choice
from visualization import charts

METHODS = ("iqr", "zscore", "isolation_forest")


def iqr_bounds(series: pd.Series, factor: float = 1.5) -> tuple[float, float]:
    q1, q3 = series.quantile(0.25), series.quantile(0.75)
    iqr = q3 - q1
    return float(q1 - factor * iqr), float(q3 + factor * iqr)


def outlier_mask(series: pd.Series, method: str = "iqr", threshold: float | None = None) -> pd.Series:
    """Boolean mask (aligned to series.index) that is True for outliers."""
    method = require_choice(method, METHODS, "outlier method")
    clean = series.dropna()
    mask = pd.Series(False, index=series.index)
    if len(clean) < 4 or clean.nunique() < 2:
        return mask
    if method == "iqr":
        low, high = iqr_bounds(clean, threshold or 1.5)
        mask.loc[clean.index] = (clean < low) | (clean > high)
    elif method == "zscore":
        z = np.abs(stats.zscore(clean.astype(float)))
        mask.loc[clean.index] = z > (threshold or 3.0)
    else:
        model = IsolationForest(contamination="auto", random_state=42)
        mask.loc[clean.index] = model.fit_predict(clean.to_numpy().reshape(-1, 1)) == -1
    return mask


def outlier_counts(df: pd.DataFrame, method: str = "iqr") -> pd.DataFrame:
    """Outlier count and percentage for every numeric column."""
    rows = []
    for col in numeric_columns(df):
        mask = outlier_mask(df[col], method)
        valid = int(df[col].notna().sum())
        rows.append({"column": col, "outliers": int(mask.sum()),
                     "outlier_pct": round(100 * mask.sum() / valid, 2) if valid else 0.0})
    return pd.DataFrame(rows, columns=["column", "outliers", "outlier_pct"])


def detect_outliers(df: pd.DataFrame, column: str | None = None, method: str = "iqr",
                    threshold: float | None = None) -> ToolResult:
    """Detect outliers in one numeric column, or give a per-column overview when column is omitted."""
    method = require_choice(method, METHODS, "outlier method")
    if column is None:
        table = outlier_counts(df, method)
        if table.empty:
            raise ToolError("The dataset has no numeric columns to check for outliers.")
        flagged = table[table["outliers"] > 0].sort_values("outliers", ascending=False)
        if flagged.empty:
            summary = f"No outliers were found in any numeric column using the {method.upper()} method."
        else:
            parts = [f"{r.column} ({r.outliers} rows, {r.outlier_pct}%)" for r in flagged.head(5).itertuples()]
            summary = f"Outliers found ({method.upper()}): " + "; ".join(parts) + "."
        return ToolResult("outlier_detection", summary, table=table, data={"method": method})

    col = find_column(df, column, "numeric")
    mask = outlier_mask(df[col], method, threshold)
    rows = df[mask]
    pct = 100 * mask.sum() / max(int(df[col].notna().sum()), 1)
    if method == "iqr":
        low, high = iqr_bounds(df[col].dropna(), threshold or 1.5)
        bounds = f" Normal range by IQR: {low:,.2f} to {high:,.2f}."
    else:
        bounds = ""
    if rows.empty:
        summary = f"No outliers were found in '{col}' using the {method.upper()} method."
    else:
        summary = (f"'{col}' has {len(rows)} outlier(s) ({pct:.2f}% of values) using {method.upper()}. "
                   f"Largest value: {df[col].max():,.2f}; smallest: {df[col].min():,.2f}.{bounds} "
                   "Outliers are unusual values, not necessarily errors - check them before removing.")
    table = rows.sort_values(col, ascending=False).head(50)
    return ToolResult("outlier_detection", summary, table=table,
                      figure=charts.box_plot(df, y=col, title=f"Distribution of {col}"),
                      data={"column": col, "method": method, "count": int(mask.sum())})
