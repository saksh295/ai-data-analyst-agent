"""Descriptive statistics, group-by and time-series tools."""
from __future__ import annotations

import numpy as np
import pandas as pd
from pandas.api import types as pdt

from data_processing import eda
from data_processing.preprocessing import (
    datetime_columns, find_column, guess_date_column, guess_measure_column, to_datetime_safe,
)
from tools.base import ToolError, ToolResult, fmt_num
from utils.validators import ValidationError, require_choice, require_positive_int
from visualization import charts

AGGS = ("sum", "mean", "median", "min", "max", "count", "nunique", "std")
FREQ_ALIASES = {
    "d": "D", "day": "D", "daily": "D", "w": "W", "week": "W", "weekly": "W",
    "m": "M", "month": "M", "monthly": "M", "q": "Q", "quarter": "Q", "quarterly": "Q",
    "y": "Y", "a": "Y", "year": "Y", "yearly": "Y", "annual": "Y", "annually": "Y",
}
FREQ_LABEL = {"D": "Daily", "W": "Weekly", "M": "Monthly", "Q": "Quarterly", "Y": "Yearly"}
YOY_SHIFT = {"M": 12, "Q": 4, "Y": 1}


def normalise_agg(agg: str | None) -> str:
    aliases = {"average": "mean", "avg": "mean", "total": "sum", "unique": "nunique", "minimum": "min", "maximum": "max"}
    agg = aliases.get(str(agg or "sum").strip().lower(), str(agg or "sum").strip().lower())
    return require_choice(agg, AGGS, "aggregation")


def normalise_freq(freq: str | None) -> str:
    key = str(freq or "M").strip().lower()
    if key not in FREQ_ALIASES:
        raise ValidationError(f"Invalid frequency '{freq}'. Use day, week, month, quarter or year.")
    return FREQ_ALIASES[key]


def aggregate_by(df: pd.DataFrame, group_cols: list[str], value_col: str | None, agg: str) -> pd.DataFrame:
    """Group and aggregate. The result column is named e.g. 'sum_revenue' (or 'count')."""
    if value_col is None:
        out = df.groupby(group_cols).size().reset_index(name="count")
        return out.sort_values("count", ascending=False).reset_index(drop=True)
    if agg not in ("count", "nunique") and not pdt.is_numeric_dtype(df[value_col]):
        raise ToolError(f"'{agg}' needs a numeric column, but '{value_col}' is not numeric.")
    name = f"{agg}_{value_col}"
    out = df.groupby(group_cols)[value_col].agg(agg).reset_index(name=name)
    return out.sort_values(name, ascending=False).reset_index(drop=True)


def period_series(df: pd.DataFrame, date_col: str, value_col: str | None, agg: str, freq: str) -> pd.DataFrame:
    """Aggregate by time period. Returns columns: period (timestamp), label, value."""
    data = df.dropna(subset=[date_col])
    if data.empty:
        raise ToolError(f"Column '{date_col}' has no valid dates.")
    periods = data[date_col].dt.to_period(freq)
    if value_col is None:
        series = data.groupby(periods).size()
    else:
        if agg not in ("count", "nunique") and not pdt.is_numeric_dtype(data[value_col]):
            raise ToolError(f"'{agg}' needs a numeric column, but '{value_col}' is not numeric.")
        series = data.groupby(periods)[value_col].agg(agg)
    out = pd.DataFrame({"period": series.index.to_timestamp(), "label": [str(p) for p in series.index],
                        "value": series.values})
    return out.sort_values("period").reset_index(drop=True)


# ------------------------------------------------------------------------------ tools
def descriptive_statistics(df: pd.DataFrame, columns: list[str] | None = None) -> ToolResult:
    """Mean, median, std, min, max, quartiles and skewness for numeric columns."""
    table = eda.descriptive_stats(df, columns)
    if table.empty:
        raise ToolError("The dataset has no numeric columns.")
    parts = [f"{r.column}: mean {fmt_num(r.mean)}, median {fmt_num(r.median)}, std {fmt_num(r.std)}, "
             f"min {fmt_num(r.min)}, max {fmt_num(r.max)}" for r in table.head(4).itertuples()]
    more = f" (+{len(table) - 4} more columns in the table)" if len(table) > 4 else ""
    return ToolResult("descriptive_statistics", "Descriptive statistics - " + "; ".join(parts) + more + ".", table=table)


def group_by_analysis(df: pd.DataFrame, group_by, value_column: str | None = None, agg: str = "sum",
                      top_n: int | None = None, ascending: bool = False) -> ToolResult:
    """Aggregate a column by one or more categories and rank the groups."""
    groups = [group_by] if isinstance(group_by, str) else list(group_by or [])
    if not groups:
        raise ToolError("Please tell me which column to group by.")
    group_cols = [find_column(df, g) for g in groups]
    agg = normalise_agg(agg)
    value_col = find_column(df, value_column) if value_column else None
    if value_col is None and agg != "count":
        value_col = guess_measure_column(df)
        if value_col is None:
            agg = "count"
    if agg == "count" and value_column is None:
        value_col = None
    table = aggregate_by(df, group_cols, value_col, agg)
    metric = table.columns[-1]
    table = table.sort_values(metric, ascending=bool(ascending)).reset_index(drop=True)
    if top_n:
        table = table.head(require_positive_int(top_n, "top_n", 1000))
    if table.empty:
        raise ToolError("No groups were found.")

    label = " / ".join(group_cols)
    what = f"{agg} of '{value_col}'" if value_col else "number of rows"
    first, last = table.iloc[0], table.iloc[-1]
    key = lambda row: " / ".join(str(row[c]) for c in group_cols)  # noqa: E731
    total = table[metric].sum() if agg in ("sum", "count") else None
    share = f" ({100 * first[metric] / total:.1f}% of the shown total)" if total else ""
    word = "lowest" if ascending else "highest"
    summary = f"By {what} per {label}, the {word} is {key(first)} with {fmt_num(first[metric])}{share}."
    if len(table) > 1:
        summary += f" The {'highest' if ascending else 'lowest'} shown is {key(last)} with {fmt_num(last[metric])}."
        summary += f" {len(table)} groups are shown."
    figure = None
    if len(group_cols) == 1:
        figure = charts.bar_chart(table.head(15), group_cols[0], metric, title=f"{what.capitalize()} by {label}")
    return ToolResult("group_by_analysis", summary, table=table, figure=figure,
                      data={"group_by": group_cols, "value_column": value_col, "agg": agg, "metric": metric})


def time_series_analysis(df: pd.DataFrame, date_column: str | None = None, value_column: str | None = None,
                         agg: str = "sum", freq: str = "M") -> ToolResult:
    """Aggregate a measure over time, with period-over-period and year-over-year change."""
    agg, freq = normalise_agg(agg), normalise_freq(freq)
    data = df
    if date_column:
        date_col = find_column(df, date_column)
        if date_col not in datetime_columns(df):
            data = df.copy()
            data[date_col] = to_datetime_safe(data[date_col])
            if data[date_col].notna().mean() < 0.5:
                raise ToolError(f"Column '{date_col}' does not look like a date column.")
    else:
        date_col = guess_date_column(df)
        if date_col is None:
            raise ToolError("No date column was detected in this dataset, so a time analysis is not possible.")
    value_col = find_column(df, value_column) if value_column else guess_measure_column(df)
    if value_col is None:
        agg = "count"
    series = period_series(data, date_col, value_col, agg, freq)
    series["change"] = series["value"].diff()
    series["pct_change"] = (series["value"].pct_change() * 100).replace([np.inf, -np.inf], np.nan)
    if freq in YOY_SHIFT:
        series["yoy_pct"] = (series["value"].pct_change(YOY_SHIFT[freq]) * 100).replace([np.inf, -np.inf], np.nan)
    table = series.drop(columns=["period"]).rename(columns={"label": "period"}).round(2)

    what = f"{agg} of '{value_col}'" if value_col else "row count"
    peak, low = series.loc[series["value"].idxmax()], series.loc[series["value"].idxmin()]
    summary = (f"{FREQ_LABEL[freq]} {what} from {series['label'].iloc[0]} to {series['label'].iloc[-1]} "
               f"({len(series)} periods). Peak: {peak['label']} ({fmt_num(peak['value'])}); "
               f"lowest: {low['label']} ({fmt_num(low['value'])}).")
    if len(series) >= 2:
        last, prev = series.iloc[-1], series.iloc[-2]
        if prev["value"]:
            summary += (f" The latest period ({last['label']}) is {100 * (last['value'] - prev['value']) / abs(prev['value']):+.1f}% "
                        f"versus the previous one; it may be incomplete.")
        if "yoy_pct" in series and pd.notna(series["yoy_pct"].iloc[-1]):
            summary += f" Year-over-year change for the latest period: {series['yoy_pct'].iloc[-1]:+.1f}%."
    ylabel = "value"
    fig = charts.line_chart(series.rename(columns={"value": ylabel}), "period", ylabel,
                            title=f"{FREQ_LABEL[freq]} {what}")
    return ToolResult("time_series_analysis", summary, table=table, figure=fig,
                      data={"date_column": date_col, "value_column": value_col, "agg": agg, "freq": freq})
