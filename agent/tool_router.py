"""Tool registry, safe tool execution and a rule-based router (used when Gemini is unavailable).

The LLM (or the rules) only chooses a tool NAME and PARAMETERS. The parameters are validated and the
numbers are always computed by the predefined Python functions - no LLM-written code is ever executed.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable

import pandas as pd

from data_processing.preprocessing import (
    categorical_columns, datetime_columns, guess_category_column, guess_measure_column, numeric_columns,
)
from tools.base import ToolError, ToolResult
from tools.correlation_tools import correlation_analysis
from tools.dataset_tools import calculate, dataset_summary, filter_and_sort, key_insights, missing_value_analysis
from tools.outlier_tools import detect_outliers
from tools.statistics_tools import descriptive_statistics, group_by_analysis, time_series_analysis
from tools.visualization_tools import create_visualization
from utils.logger import get_logger
from utils.validators import ValidationError, validate_dataframe

logger = get_logger("tool_router")


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    parameters: dict[str, str]
    func: Callable[..., ToolResult]


TOOLS: dict[str, ToolSpec] = {t.name: t for t in [
    ToolSpec("dataset_summary", "Overview of the dataset: rows, columns, types, missing values, duplicates.", {}, dataset_summary),
    ToolSpec("key_insights", "Summary of the most important findings in the data (best/worst categories, trends, data quality, correlations).", {}, key_insights),
    ToolSpec("missing_value_analysis", "Missing values per column.", {}, missing_value_analysis),
    ToolSpec("descriptive_statistics", "Mean, median, std, min, max, quartiles for numeric columns.",
             {"columns": "optional list of numeric column names"}, descriptive_statistics),
    ToolSpec("group_by_analysis", "Aggregate a numeric column by category (e.g. revenue by product) and rank groups.",
             {"group_by": "column name or list of column names", "value_column": "numeric column (omit to count rows)",
              "agg": "sum|mean|median|min|max|count|nunique|std", "top_n": "integer, optional",
              "ascending": "true to rank lowest first (default false)"}, group_by_analysis),
    ToolSpec("filter_and_sort", "List rows matching conditions, optionally sorted.",
             {"filters": "list of {column, op, value}; op is eq|ne|gt|gte|lt|lte|contains|in", "sort_by": "column name",
              "ascending": "boolean", "limit": "integer (default 20)", "columns": "optional list of columns to show"}, filter_and_sort),
    ToolSpec("correlation_analysis", "Correlations between numeric columns and strongest pairs.",
             {"columns": "optional list of numeric columns", "method": "pearson|spearman|kendall",
              "threshold": "minimum absolute correlation to list (default 0.5)"}, correlation_analysis),
    ToolSpec("outlier_detection", "Find unusual values in a numeric column (or overview of all numeric columns).",
             {"column": "numeric column (omit for overview)", "method": "iqr|zscore|isolation_forest", "threshold": "optional: IQR factor (default 1.5) or z-score cutoff (default 3)"}, detect_outliers),
    ToolSpec("time_series_analysis", "Trend of a measure over time with period and year-over-year change.",
             {"date_column": "date column", "value_column": "numeric column", "agg": "sum|mean|median|min|max|count",
              "freq": "day|week|month|quarter|year"}, time_series_analysis),
    ToolSpec("create_visualization", "Draw a chart. Use when the user asks to plot/chart/show a graph.",
             {"chart_type": "bar|line|pie|histogram|scatter|box|heatmap", "x": "column", "y": "numeric column",
              "agg": "sum|mean|median|min|max|count", "color": "optional column", "top_n": "integer, optional",
              "freq": "day|week|month|quarter|year (for time charts)", "bins": "integer (histogram)",
              "title": "optional string"}, create_visualization),
    ToolSpec("calculate", "A single number: sum, mean, median, min, max, count, nunique or std of a column, with optional filters.",
             {"column": "column name (omit to count rows)", "operation": "sum|mean|median|min|max|count|nunique|std",
              "filters": "optional list of {column, op, value}"}, calculate),
]}


def tool_catalog_text() -> str:
    lines = []
    for spec in TOOLS.values():
        params = "; ".join(f"{k}: {v}" for k, v in spec.parameters.items()) or "no parameters"
        lines.append(f"- {spec.name}: {spec.description} Parameters -> {params}")
    return "\n".join(lines)


def execute_tool(name: str, params: dict | None, df: pd.DataFrame) -> ToolResult:
    """Validate the tool name and parameters, then run the matching Python function."""
    spec = TOOLS.get(name)
    if spec is None:
        raise ToolError(f"Unknown tool '{name}'.")
    if params is None:
        params = {}
    if not isinstance(params, dict):
        raise ToolError("Tool parameters must be an object.")
    unknown = set(params) - set(spec.parameters)
    if unknown:
        logger.warning("Dropping unknown parameters for %s: %s", name, sorted(unknown))
    clean = {k: v for k, v in params.items() if k in spec.parameters and v is not None and v != ""}
    try:
        validate_dataframe(df)
        logger.info("Executing tool %s with %s", name, clean)
        return spec.func(df, **clean)
    except ToolError:
        raise
    except ValidationError as exc:
        raise ToolError(str(exc)) from exc
    except Exception as exc:
        logger.exception("Tool %s crashed", name)
        raise ToolError(f"The analysis '{name}' failed unexpectedly ({type(exc).__name__}). "
                        "Try rephrasing the question or check the column names.") from exc


# --------------------------------------------------------------------------- rule-based routing
def _words(text: str) -> str:
    words = re.sub(r"[^a-z0-9]+", " ", str(text).lower()).split()
    return " " + " ".join(w[:-1] if len(w) > 3 and w.endswith("s") else w for w in words) + " "


def mentioned_columns(question: str, df: pd.DataFrame) -> list[str]:
    """Columns whose name appears in the question, in order of appearance."""
    q = _words(question)
    found = []
    for col in df.columns:
        name = _words(col)
        if len(name.strip()) >= 2 and name in q:
            found.append((q.find(name), col))
    return [c for _, c in sorted(found)]


def detect_value_filters(question: str, df: pd.DataFrame) -> list[dict]:
    """Find category values named in the question (e.g. 'North') and turn them into equality filters."""
    q = _words(question)
    filters = []
    for col in categorical_columns(df):
        if df[col].nunique(dropna=True) > 50:
            continue
        for value in df[col].dropna().unique():
            v = _words(value)
            if len(v.strip()) >= 3 and v in q:
                filters.append({"column": col, "op": "eq", "value": str(value)})
                break
    return filters


def _infer_agg(q: str, default: str = "sum") -> str:
    if re.search(r"\b(average|mean|avg)\b", q):
        return "mean"
    if "median" in q:
        return "median"
    if re.search(r"\b(count|how many|number of)\b", q):
        return "count"
    if re.search(r"\b(max|maximum|largest|biggest)\b", q):
        return "max"
    if re.search(r"\b(min|minimum|smallest)\b", q):
        return "min"
    return default


def _infer_freq(q: str) -> str:
    for word, freq in (("daily", "day"), ("day", "day"), ("week", "week"), ("quarter", "quarter"),
                       ("year", "year"), ("annual", "year"), ("yoy", "year"), ("month", "month")):
        if word in q:
            return freq
    return "month"


def rule_based_route(question: str, df: pd.DataFrame, previous: dict | None = None) -> tuple[str, dict]:
    """Keyword-based tool selection. Returns (tool_name, params). Deterministic and offline."""
    q = question.lower()
    cols = mentioned_columns(q, df)
    nums = [c for c in cols if c in numeric_columns(df)]
    cats = [c for c in cols if c in categorical_columns(df)]
    dates = [c for c in cols if c in datetime_columns(df)]
    top = re.search(r"(?:top|first|bottom|last)\s+(\d+)|(\d+)\s+(?:best|top|highest|lowest|worst)", q)
    top_n = int(next(g for g in top.groups() if g)) if top else None
    ascending = bool(re.search(r"\b(lowest|least|worst|bottom|smallest|fewest)\b", q))

    # ---- follow-ups that refer to the previous answer
    if previous and previous.get("tool"):
        prev_tool, prev_params = previous["tool"], dict(previous.get("params") or {})
        if top_n and prev_tool == "group_by_analysis":
            return prev_tool, {**prev_params, "top_n": top_n, "ascending": ascending or prev_params.get("ascending", False)}
        if top_n and prev_tool == "create_visualization":
            return prev_tool, {**prev_params, "top_n": top_n}
        if re.search(r"\b(plot|chart|graph|visuali[sz]e)\b", q) and re.search(r"\b(this|that|it|these|same)\b", q):
            if prev_tool == "group_by_analysis" and prev_params.get("group_by"):
                group = prev_params["group_by"]
                return "create_visualization", {"chart_type": "pie" if "pie" in q else "bar",
                                                "x": group[0] if isinstance(group, list) else group,
                                                "y": prev_params.get("value_column"), "agg": prev_params.get("agg", "sum"),
                                                "top_n": prev_params.get("top_n")}
            if prev_tool == "time_series_analysis":
                return "create_visualization", {"chart_type": "line", "x": prev_params.get("date_column"),
                                                "y": prev_params.get("value_column"), "agg": prev_params.get("agg", "sum"),
                                                "freq": prev_params.get("freq", "month")}

    # ---- charts
    if re.search(r"\b(plot|chart|graph|visuali[sz]e|histogram|pie|scatter|box ?plot|heat ?map)\b", q):
        chart = "bar"
        if "pie" in q:
            chart = "pie"
        elif "histogram" in q or "distribution" in q:
            chart = "histogram"
        elif "scatter" in q:
            chart = "scatter"
        elif "box" in q:
            chart = "box"
        elif "heat" in q or "correlation" in q:
            chart = "heatmap"
        elif re.search(r"\b(line|trend|over time|monthly|daily|weekly|yearly|by (month|year|week|day|quarter))\b", q):
            chart = "line"
        params: dict = {"chart_type": chart, "agg": _infer_agg(q), "freq": _infer_freq(q)}
        if chart == "scatter" and len(nums) >= 2:
            params.update(x=nums[0], y=nums[1])
        elif chart in ("histogram", "box"):
            if nums:
                params["x" if chart == "histogram" else "y"] = nums[0]
            if chart == "box" and cats:
                params["x"] = cats[0]
        else:
            if dates:
                params["x"] = dates[0]
            elif cats:
                params["x"] = cats[0]
            if nums:
                params["y"] = nums[0]
        if top_n:
            params["top_n"] = top_n
        return "create_visualization", params

    if re.search(r"\b(insights?|findings?|takeaways?|key points?|important)\b", q):
        return "key_insights", {}
    early_filters = detect_value_filters(q, df)
    if early_filters and re.search(r"\b(list|rows|records|orders|filter|where|sort\w*)\b", q) \
            and not re.search(r"\b(total|sum|average|mean|count|how many)\b", q):
        params = {"filters": early_filters, "limit": top_n or 20, "ascending": ascending}
        if nums:
            params["sort_by"] = nums[0]
        return "filter_and_sort", params
    if re.search(r"\b(missing|null|nan|blank|empty)\b", q):
        return "missing_value_analysis", {}
    if re.search(r"\b(outlier|anomal\w*|unusual|abnormal|extreme)\b", q):
        return "outlier_detection", {"column": nums[0]} if nums else {}
    if re.search(r"\b(correlat\w*|relationship)\b", q):
        return "correlation_analysis", {"columns": nums} if len(nums) >= 2 else {}
    if re.search(r"\b(trend|monthly|weekly|daily|yearly|annual\w*|quarterly|over time|years?|months?|quarters?|weeks?|yoy|seasonal\w*)\b", q):
        params = {"agg": _infer_agg(q), "freq": _infer_freq(q)}
        if dates:
            params["date_column"] = dates[0]
        if nums:
            params["value_column"] = nums[0]
        return "time_series_analysis", params
    if re.search(r"\b(summary|overview|summari[sz]e|duplicates?|data types?|dtypes?|shape|structure|columns|rows|records)\b", q) \
            and not re.search(r"\b(list|show|find|sort)\b.*\b(rows|records)\b", q) and not cats and not nums:
        return "dataset_summary", {}

    has_rank_word = bool(re.search(r"\b(which|top|best|worst|highest|lowest|most|least|each|per|by|rank\w*|compare|comparison)\b", q))
    if cats or (has_rank_word and guess_category_column(df) and not nums and not re.search(r"\b(total|sum|average|mean)\b", q)) \
            or (re.search(r"\b(which|top|best|worst|each|per)\b", q) and guess_category_column(df)):
        group = cats[:2] if cats else [guess_category_column(df)]
        params = {"group_by": group if len(group) > 1 else group[0], "agg": _infer_agg(q)}
        value = nums[0] if nums else guess_measure_column(df)
        if params["agg"] == "count" or value is None:
            params["agg"] = "count"
        else:
            params["value_column"] = value
        if top_n:
            params["top_n"] = top_n
        if ascending:
            params["ascending"] = True
        # a value named in the question (e.g. "North") means the user wants filtering/comparison of those groups
        return "group_by_analysis", params

    filters = detect_value_filters(q, df)
    if re.search(r"\b(list|rows|records|sort|filter|where|find)\b", q):
        params = {"limit": top_n or 20, "ascending": ascending}
        if filters:
            params["filters"] = filters
        if nums:
            params["sort_by"] = nums[0]
        return "filter_and_sort", params
    if re.search(r"\b(total|sum|average|mean|avg|count|how many|number of|max\w*|min\w*|median|highest|lowest|largest|smallest|std)\b", q):
        agg = _infer_agg(q)
        if agg == "sum" and re.search(r"\b(highest|largest)\b", q):
            agg = "max"
        elif agg == "sum" and re.search(r"\b(lowest|smallest)\b", q):
            agg = "min"
        params = {"operation": agg}
        column = nums[0] if nums else (None if agg == "count" else guess_measure_column(df))
        if column:
            params["column"] = column
        if filters:
            params["filters"] = filters
        return "calculate", params
    if re.search(r"\b(statistic\w*|describe|std|deviation|distribution|spread)\b", q):
        return "descriptive_statistics", {"columns": nums} if nums else {}
    return "dataset_summary", {}
