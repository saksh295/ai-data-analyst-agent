"""Column typing, fuzzy column lookup, auto type conversion and shared filtering."""
from __future__ import annotations

import difflib
import re
import warnings
from typing import Any, Iterable

import numpy as np
import pandas as pd
from pandas.api import types as pdt

from utils.validators import ValidationError

_DATE_PATTERN = re.compile(r"^\s*\d{1,4}[-/.]\d{1,2}[-/.]\d{1,4}([ T]\d{1,2}:\d{2}(:\d{2})?)?\s*$")
MEASURE_HINTS = ("revenue", "sales", "amount", "profit", "total", "income", "price", "cost", "value", "quantity")
CATEGORY_HINTS = ("product", "category", "region", "segment", "type", "name", "country", "city", "state", "department")


# --------------------------------------------------------------------------- column kinds
def numeric_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if pdt.is_numeric_dtype(df[c]) and not pdt.is_bool_dtype(df[c])]


def datetime_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if pdt.is_datetime64_any_dtype(df[c])]


def categorical_columns(df: pd.DataFrame) -> list[str]:
    numeric = set(numeric_columns(df))
    dates = set(datetime_columns(df))
    return [c for c in df.columns if c not in numeric and c not in dates]


def column_kind(df: pd.DataFrame, column: str) -> str:
    if column in datetime_columns(df):
        return "datetime"
    if column in numeric_columns(df):
        return "numeric"
    return "categorical"


# --------------------------------------------------------------------------- name resolution
def _norm(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(text).lower())


def find_column(df: pd.DataFrame, name: Any, kind: str | None = None) -> str:
    """Resolve a (possibly loosely written) column name to a real column.

    kind may be 'numeric', 'datetime' or 'categorical' to restrict candidates.
    Raises ValidationError with suggestions when nothing matches.
    """
    if name is None or str(name).strip() == "":
        raise ValidationError("A column name is required.")
    pool = list(df.columns)
    if kind == "numeric":
        pool = numeric_columns(df)
    elif kind == "datetime":
        pool = datetime_columns(df)
    elif kind == "categorical":
        pool = categorical_columns(df)
    wanted = str(name)
    if wanted in pool:
        return wanted
    lowered = {str(c).lower(): c for c in pool}
    if wanted.lower().strip() in lowered:
        return lowered[wanted.lower().strip()]
    normalised = {_norm(c): c for c in pool}
    if _norm(wanted) in normalised and _norm(wanted):
        return normalised[_norm(wanted)]
    close = difflib.get_close_matches(_norm(wanted), list(normalised), n=1, cutoff=0.8)
    if close:
        return normalised[close[0]]
    suggestions = difflib.get_close_matches(wanted, [str(c) for c in pool], n=3, cutoff=0.4)
    hint = f" Did you mean: {', '.join(suggestions)}?" if suggestions else ""
    label = f"{kind} " if kind else ""
    raise ValidationError(f"Column '{wanted}' was not found among the {label}columns.{hint}")


def guess_measure_column(df: pd.DataFrame) -> str | None:
    nums = numeric_columns(df)
    for hint in MEASURE_HINTS:
        for col in nums:
            if hint in str(col).lower():
                return col
    return nums[0] if nums else None


def guess_date_column(df: pd.DataFrame) -> str | None:
    dates = datetime_columns(df)
    return dates[0] if dates else None


def guess_category_column(df: pd.DataFrame, max_unique: int = 60) -> str | None:
    cats = [c for c in categorical_columns(df) if 1 < df[c].nunique(dropna=True) <= max_unique]
    for hint in CATEGORY_HINTS:
        for col in cats:
            if hint in str(col).lower():
                return col
    cats.sort(key=lambda c: df[c].nunique(dropna=True))
    return cats[0] if cats else None


# --------------------------------------------------------------------------- type conversion
def _looks_like_dates(series: pd.Series) -> bool:
    sample = series.dropna().astype(str).head(200)
    if sample.empty:
        return False
    return sample.map(lambda v: bool(_DATE_PATTERN.match(v))).mean() >= 0.8


def to_datetime_safe(series: pd.Series) -> pd.Series:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return pd.to_datetime(series, errors="coerce")


def to_numeric_safe(series: pd.Series) -> pd.Series:
    if pdt.is_numeric_dtype(series):
        return series
    cleaned = series.astype(str).str.replace(r"[,\s$€£₹%]", "", regex=True)
    cleaned = cleaned.replace({"": np.nan, "nan": np.nan, "None": np.nan, "NaN": np.nan})
    return pd.to_numeric(cleaned, errors="coerce")


def auto_convert_types(df: pd.DataFrame) -> pd.DataFrame:
    """Convert text columns that clearly hold dates or numbers into proper dtypes."""
    out = df.copy()
    for col in out.columns:
        series = out[col]
        if pdt.is_numeric_dtype(series) or pdt.is_datetime64_any_dtype(series) or pdt.is_bool_dtype(series):
            continue
        non_null = series.notna().sum()
        if non_null == 0:
            continue
        if _looks_like_dates(series):
            converted = to_datetime_safe(series)
            if converted.notna().sum() / non_null >= 0.9:
                out[col] = converted
                continue
        converted = to_numeric_safe(series)
        if converted.notna().sum() / non_null >= 0.95:
            out[col] = converted
    return out


# --------------------------------------------------------------------------- filtering
_OP_ALIASES = {
    "==": "eq", "=": "eq", "eq": "eq", "equals": "eq", "is": "eq",
    "!=": "ne", "ne": "ne", "not_equals": "ne",
    ">": "gt", "gt": "gt", ">=": "gte", "gte": "gte",
    "<": "lt", "lt": "lt", "<=": "lte", "lte": "lte",
    "contains": "contains", "in": "in",
}


def apply_filters(df: pd.DataFrame, filters: Iterable[dict] | None) -> pd.DataFrame:
    """Apply a list of {column, op, value} filters (all must match). No code is evaluated."""
    if not filters:
        return df
    if isinstance(filters, dict):
        filters = [filters]
    mask = pd.Series(True, index=df.index)
    for item in filters:
        if not isinstance(item, dict) or "column" not in item or "value" not in item:
            raise ValidationError("Each filter needs 'column', 'op' and 'value'.")
        col = find_column(df, item["column"])
        op = _OP_ALIASES.get(str(item.get("op", "eq")).strip().lower())
        if op is None:
            raise ValidationError(f"Unsupported filter operator '{item.get('op')}'.")
        value = item["value"]
        series = df[col]
        kind = column_kind(df, col)
        try:
            if kind == "numeric":
                value = [float(v) for v in value] if op == "in" else float(value)
            elif kind == "datetime":
                value = [pd.Timestamp(v) for v in value] if op == "in" else pd.Timestamp(value)
        except (TypeError, ValueError):
            raise ValidationError(f"Value {value!r} is not valid for column '{col}'.") from None

        if kind == "categorical":
            text = series.astype(str).str.lower()
            if op == "in":
                cond = text.isin([str(v).lower() for v in (value if isinstance(value, list) else [value])])
            elif op == "contains":
                cond = text.str.contains(re.escape(str(value).lower()), na=False)
            elif op == "eq":
                cond = text == str(value).lower()
            elif op == "ne":
                cond = text != str(value).lower()
            else:
                raise ValidationError(f"Operator '{op}' is not valid for text column '{col}'.")
        else:
            if op == "in":
                cond = series.isin(value if isinstance(value, list) else [value])
            elif op == "contains":
                raise ValidationError(f"'contains' is only valid for text columns, not '{col}'.")
            else:
                cond = {"eq": series == value, "ne": series != value, "gt": series > value,
                        "gte": series >= value, "lt": series < value, "lte": series <= value}[op]
        mask &= cond.fillna(False)
    return df[mask]
