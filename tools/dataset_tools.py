"""Dataset summary, missing values, filtering/sorting and safe calculations."""
from __future__ import annotations

import pandas as pd
from pandas.api import types as pdt

from data_processing import eda
from data_processing.preprocessing import apply_filters, find_column
from tools.base import ToolError, ToolResult, fmt_num
from tools.statistics_tools import normalise_agg
from utils.validators import require_positive_int
from visualization import charts


def dataset_summary(df: pd.DataFrame) -> ToolResult:
    """Shape, column types, missing values and duplicates."""
    ov = eda.dataset_overview(df)
    summary = (f"The dataset has {ov['rows']:,} rows and {ov['columns']} columns "
               f"({ov['numeric_columns']} numeric, {ov['categorical_columns']} categorical, "
               f"{ov['datetime_columns']} date/time). It uses about {ov['memory_mb']} MB of memory, has "
               f"{ov['missing_cells']:,} missing cells ({ov['missing_pct']}%) and {ov['duplicate_rows']:,} duplicate rows.")
    return ToolResult("dataset_summary", summary, table=eda.column_info(df), data=ov)


def missing_value_analysis(df: pd.DataFrame) -> ToolResult:
    """Count and percentage of missing values per column."""
    table = eda.missing_summary(df)
    if table.empty:
        return ToolResult("missing_value_analysis", "There are no missing values in this dataset.")
    worst = table.iloc[0]
    summary = (f"{len(table)} of {df.shape[1]} columns have missing values. The most affected is '{worst['column']}' "
               f"with {int(worst['missing']):,} missing values ({worst['missing_pct']}%). "
               f"In total {int(table['missing'].sum()):,} cells are empty.")
    fig = charts.bar_chart(table, "column", "missing_pct", title="Missing values (%) by column")
    return ToolResult("missing_value_analysis", summary, table=table, figure=fig)


def filter_and_sort(df: pd.DataFrame, filters: list[dict] | None = None, sort_by: str | None = None,
                    ascending: bool = False, limit: int = 20, columns: list[str] | None = None) -> ToolResult:
    """Filter rows with validated conditions, sort, and return the first rows."""
    limit = require_positive_int(limit, "limit", 1000)
    data = apply_filters(df, filters)
    if data.empty:
        return ToolResult("filter_and_sort", f"No rows match the filters (0 of {len(df):,} rows).", table=data)
    if sort_by:
        data = data.sort_values(find_column(df, sort_by), ascending=bool(ascending))
    if columns:
        data = data[[find_column(df, c) for c in columns]]
    sort_text = f", sorted by '{find_column(df, sort_by)}' ({'ascending' if ascending else 'descending'})" if sort_by else ""
    summary = f"{len(apply_filters(df, filters)):,} of {len(df):,} rows match; showing the first {min(limit, len(data))}{sort_text}."
    return ToolResult("filter_and_sort", summary, table=data.head(limit))


def calculate(df: pd.DataFrame, column: str | None = None, operation: str = "sum",
              filters: list[dict] | None = None) -> ToolResult:
    """Safe calculation (sum, mean, median, min, max, count, nunique, std) with optional filters."""
    operation = normalise_agg(operation)
    data = apply_filters(df, filters)
    filt = f" after applying {len(filters)} filter(s)" if filters else ""
    if data.empty:
        raise ToolError("No rows match the given filters, so nothing can be calculated.")
    if column is None:
        if operation != "count":
            raise ToolError(f"Please specify which column to {operation}.")
        value, label = len(data), "rows"
    else:
        col = find_column(df, column)
        series = data[col]
        if operation in ("sum", "mean", "median", "std") and not pdt.is_numeric_dtype(series):
            raise ToolError(f"Cannot compute {operation} of '{col}' because it is not numeric.")
        if operation in ("min", "max") and not (pdt.is_numeric_dtype(series) or pdt.is_datetime64_any_dtype(series)):
            raise ToolError(f"Cannot compute {operation} of '{col}' because it is not numeric or a date.")
        value, label = getattr(series, operation)(), f"'{col}'"
    shown = value.strftime("%Y-%m-%d") if hasattr(value, "strftime") else fmt_num(value)
    summary = f"The {operation} of {label} is {shown}{filt} (based on {len(data):,} rows)."
    return ToolResult("calculate", summary, table=pd.DataFrame({"operation": [operation], "column": [column or "(rows)"],
                                                              "result": [shown]}), data={"value": value})


def key_insights(df: pd.DataFrame) -> ToolResult:
    """Plain-language key findings computed from the data (top/bottom categories, trends, quality, correlations)."""
    items = eda.generate_insights(df)
    return ToolResult("key_insights", "Key findings:\n" + "\n".join(f"- {i}" for i in items), data={"insights": items})
