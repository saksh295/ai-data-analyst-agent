"""Chart-creating tool: validates parameters, computes the data with Pandas, then draws with Plotly."""
from __future__ import annotations

import pandas as pd

from data_processing.preprocessing import (
    datetime_columns, find_column, guess_category_column, guess_date_column,
    guess_measure_column, numeric_columns,
)
from tools.base import ToolError, ToolResult
from tools.correlation_tools import correlation_matrix
from tools.statistics_tools import FREQ_LABEL, aggregate_by, normalise_agg, normalise_freq, period_series
from utils.validators import require_choice, require_positive_int
from visualization import charts

CHART_TYPES = ("bar", "line", "pie", "histogram", "scatter", "box", "heatmap")
MAX_SCATTER_POINTS = 5000


def _top_n_with_other(table: pd.DataFrame, label: str, metric: str, top_n: int) -> pd.DataFrame:
    if len(table) <= top_n:
        return table
    head, tail = table.head(top_n), table.iloc[top_n:]
    other = pd.DataFrame({label: ["Other"], metric: [tail[metric].sum()]})
    return pd.concat([head, other], ignore_index=True)


def create_visualization(df: pd.DataFrame, chart_type: str, x: str | None = None, y: str | None = None,
                         agg: str = "sum", color: str | None = None, top_n: int | None = None,
                         freq: str = "M", bins: int = 30, title: str | None = None) -> ToolResult:
    """Create a bar, line, pie, histogram, scatter, box plot or correlation heatmap."""
    chart_type = require_choice(chart_type, CHART_TYPES, "chart type")
    agg = normalise_agg(agg)
    bins = require_positive_int(bins, "bins", 500)
    top_n = require_positive_int(top_n, "top_n", 100) if top_n else None
    x_col = find_column(df, x) if x else None
    y_col = find_column(df, y) if y else None
    color_col = find_column(df, color) if color else None

    if chart_type == "heatmap":
        corr = correlation_matrix(df)
        return ToolResult("create_visualization", f"Correlation heatmap of {len(corr)} numeric columns.",
                          table=corr.round(3), figure=charts.correlation_heatmap(corr, title or "Correlation heatmap"))

    if chart_type == "histogram":
        col = find_column(df, x_col or y_col, "numeric") if (x_col or y_col) else guess_measure_column(df)
        if col is None:
            raise ToolError("A histogram needs a numeric column.")
        s = df[col].dropna()
        summary = (f"Histogram of '{col}' ({len(s):,} values): mean {s.mean():,.2f}, median {s.median():,.2f}, "
                   f"min {s.min():,.2f}, max {s.max():,.2f}.")
        return ToolResult("create_visualization", summary, figure=charts.histogram(df, col, bins, title or f"Distribution of {col}"))

    if chart_type == "scatter":
        nums = numeric_columns(df)
        x_col = find_column(df, x_col, "numeric") if x_col else (nums[0] if nums else None)
        y_col = find_column(df, y_col, "numeric") if y_col else (nums[1] if len(nums) > 1 else None)
        if x_col is None or y_col is None:
            raise ToolError("A scatter plot needs two numeric columns.")
        data = df[[c for c in {x_col, y_col, color_col} if c]].dropna(subset=[x_col, y_col])
        if len(data) > MAX_SCATTER_POINTS:
            data = data.sample(MAX_SCATTER_POINTS, random_state=42)
        corr = data[x_col].corr(data[y_col])
        summary = (f"Scatter plot of '{y_col}' against '{x_col}' ({len(data):,} points). "
                   f"Pearson correlation: {corr:+.2f} (association only, not causation).")
        return ToolResult("create_visualization", summary,
                          figure=charts.scatter_plot(data, x_col, y_col, color_col, title or f"{y_col} vs {x_col}"))

    if chart_type == "box":
        value = find_column(df, y_col or x_col, "numeric") if (y_col or x_col) else guess_measure_column(df)
        group = color_col or (x_col if (x_col and y_col and x_col != value) else None)
        if value is None:
            raise ToolError("A box plot needs a numeric column.")
        data = df
        if group:
            keep = df[group].value_counts().head(10).index
            data = df[df[group].isin(keep)]
        s = df[value].dropna()
        summary = (f"Box plot of '{value}'{f' by {group}' if group else ''}: median {s.median():,.2f}, "
                   f"Q1 {s.quantile(.25):,.2f}, Q3 {s.quantile(.75):,.2f}.")
        return ToolResult("create_visualization", summary, figure=charts.box_plot(data, value, group, title or f"{value} distribution"))

    # ---- aggregated charts: bar, line, pie
    value_col = y_col or (guess_measure_column(df) if agg != "count" else None)
    if value_col is not None and agg not in ("count", "nunique"):
        value_col = find_column(df, value_col, "numeric")
    metric_name = f"{agg}_{value_col}" if value_col else "count"
    what = f"{agg} of {value_col}" if value_col else "number of rows"

    if chart_type == "line" or (x_col and x_col in datetime_columns(df)):
        date_col = x_col if x_col in datetime_columns(df) else (guess_date_column(df) if not x_col else None)
        if date_col is not None:
            freq_key = normalise_freq(freq)
            series = period_series(df, date_col, value_col, agg, freq_key).rename(columns={"value": metric_name})
            fig_title = title or f"{FREQ_LABEL[freq_key]} {what}"
            fig = (charts.line_chart(series, "period", metric_name, fig_title) if chart_type != "bar"
                   else charts.bar_chart(series, "period", metric_name, fig_title))
            summary = (f"{FREQ_LABEL[freq_key]} {what}: {len(series)} periods, peak {series['label'][series[metric_name].idxmax()]} "
                       f"({series[metric_name].max():,.2f}), lowest {series['label'][series[metric_name].idxmin()]} "
                       f"({series[metric_name].min():,.2f}).")
            return ToolResult("create_visualization", summary, table=series[["label", metric_name]].rename(columns={"label": "period"}), figure=fig)
        if chart_type == "line" and x_col is None:
            raise ToolError("No date column was detected. Please choose an x column for the line chart.")

    category = x_col or guess_category_column(df)
    if category is None:
        raise ToolError("Could not find a category column for the chart. Please specify one.")
    if category in numeric_columns(df) and df[category].nunique() > 50:
        raise ToolError(f"'{category}' has too many distinct numeric values for a {chart_type} chart; try a histogram.")
    table = aggregate_by(df, [category], value_col, agg)
    metric = table.columns[-1]
    default_top = 15 if chart_type == "bar" else 8
    if chart_type == "line":
        table = table.sort_values(category)
    elif chart_type == "pie":
        table = _top_n_with_other(table, category, metric, top_n or default_top)
    else:
        table = table.head(top_n or default_top)
    best = table.sort_values(metric, ascending=False).iloc[0]
    summary = f"{chart_type.capitalize()} chart of {what} by {category}. Highest: {best[category]} ({best[metric]:,.2f})."
    fig_title = title or f"{what.capitalize()} by {category}"
    if chart_type == "pie":
        fig = charts.pie_chart(table, category, metric, fig_title)
    elif chart_type == "line":
        fig = charts.line_chart(table, category, metric, fig_title)
    else:
        fig = charts.bar_chart(table, category, metric, fig_title)
    return ToolResult("create_visualization", summary, table=table, figure=fig)
