"""Correlation analysis between numeric columns."""
from __future__ import annotations

import pandas as pd

from data_processing.preprocessing import find_column, numeric_columns
from tools.base import ToolError, ToolResult
from utils.validators import require_choice
from visualization import charts


def correlation_matrix(df: pd.DataFrame, columns: list[str] | None = None, method: str = "pearson") -> pd.DataFrame:
    method = require_choice(method, ("pearson", "spearman", "kendall"), "correlation method")
    cols = [find_column(df, c, "numeric") for c in columns] if columns else numeric_columns(df)
    if len(cols) < 2:
        raise ToolError("At least two numeric columns are needed for correlation analysis.")
    return df[cols].corr(method=method)


def strong_pairs(corr: pd.DataFrame, threshold: float = 0.5) -> pd.DataFrame:
    rows = []
    cols = list(corr.columns)
    for i, a in enumerate(cols):
        for b in cols[i + 1:]:
            value = corr.loc[a, b]
            if pd.notna(value) and abs(value) >= threshold:
                rows.append({"column_a": a, "column_b": b, "correlation": round(float(value), 3)})
    out = pd.DataFrame(rows, columns=["column_a", "column_b", "correlation"])
    if out.empty:
        return out
    return out.reindex(out["correlation"].abs().sort_values(ascending=False).index).reset_index(drop=True)


def correlation_analysis(df: pd.DataFrame, columns: list[str] | None = None, method: str = "pearson",
                         threshold: float = 0.5) -> ToolResult:
    """Correlation matrix, heatmap and the strongest column pairs."""
    corr = correlation_matrix(df, columns, method)
    pairs = strong_pairs(corr, float(threshold))
    if pairs.empty:
        summary = f"No pair of numeric columns has an absolute {method} correlation of {threshold} or more."
    else:
        top = pairs.head(3)
        text = "; ".join(f"{r.column_a} vs {r.column_b}: {r.correlation:+.2f}" for r in top.itertuples())
        summary = (f"Strongest {method} correlations: {text}. Correlation shows that values move together; "
                   "it does not prove that one column causes the other.")
    return ToolResult("correlation_analysis", summary, table=pairs if not pairs.empty else corr.round(3),
                      figure=charts.correlation_heatmap(corr), data={"matrix": corr})
