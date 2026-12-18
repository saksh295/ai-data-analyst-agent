"""Data cleaning operations. Each operation returns a NEW DataFrame so it can be previewed,
applied, or discarded; the original upload is never modified here."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from pandas.api import types as pdt

from data_processing.preprocessing import (
    apply_filters, find_column, to_datetime_safe, to_numeric_safe,
)
from tools.base import ToolError
from tools.outlier_tools import iqr_bounds, outlier_mask
from utils.validators import ValidationError, require_choice

# Used by the UI to build forms and by tests.
CLEANING_OPERATIONS = {
    "drop_missing_rows": "Remove rows with missing values",
    "fill_missing": "Fill missing values",
    "drop_duplicates": "Remove duplicate rows",
    "convert_type": "Convert a column's data type",
    "rename_column": "Rename a column",
    "filter_rows": "Keep only rows matching a condition",
    "handle_outliers": "Remove or cap outliers",
    "drop_columns": "Drop columns",
}


@dataclass
class CleaningResult:
    df: pd.DataFrame
    description: str
    rows_before: int
    rows_after: int
    missing_before: int
    missing_after: int

    @property
    def rows_changed(self) -> int:
        return self.rows_after - self.rows_before


def _result(before: pd.DataFrame, after: pd.DataFrame, text: str) -> CleaningResult:
    return CleaningResult(after.reset_index(drop=True), text, len(before), len(after),
                          int(before.isna().sum().sum()), int(after.isna().sum().sum()))


def drop_missing_rows(df: pd.DataFrame, columns: list[str] | None = None, how: str = "any") -> CleaningResult:
    how = require_choice(how, ("any", "all"), "'how'")
    subset = [find_column(df, c) for c in columns] if columns else None
    out = df.dropna(subset=subset, how=how)
    return _result(df, out, f"Removed {len(df) - len(out):,} row(s) with missing values.")


def fill_missing(df: pd.DataFrame, column: str | None = None, strategy: str = "median", value=None) -> CleaningResult:
    strategy = require_choice(strategy, ("mean", "median", "mode", "constant", "ffill", "bfill"), "strategy")
    out = df.copy()
    targets = [find_column(df, column)] if column else [c for c in df.columns if df[c].isna().any()]
    filled = 0
    for col in targets:
        missing = int(out[col].isna().sum())
        if not missing:
            continue
        numeric = pdt.is_numeric_dtype(out[col])
        if strategy in ("mean", "median"):
            if not numeric:
                if column:
                    raise ToolError(f"'{strategy}' can only fill numeric columns; '{col}' is not numeric.")
                strategy_col = "mode"
            else:
                strategy_col = strategy
        else:
            strategy_col = strategy
        if strategy_col == "mean":
            out[col] = out[col].fillna(out[col].mean())
        elif strategy_col == "median":
            out[col] = out[col].fillna(out[col].median())
        elif strategy_col == "mode":
            mode = out[col].mode(dropna=True)
            if mode.empty:
                continue
            out[col] = out[col].fillna(mode.iloc[0])
        elif strategy_col == "constant":
            if value is None or str(value) == "":
                raise ToolError("A constant value is required for the 'constant' strategy.")
            fill = to_numeric_safe(pd.Series([value])).iloc[0] if numeric else value
            if numeric and pd.isna(fill):
                raise ToolError(f"'{value}' is not a valid number for column '{col}'.")
            out[col] = out[col].fillna(fill)
        elif strategy_col == "ffill":
            out[col] = out[col].ffill()
        else:
            out[col] = out[col].bfill()
        filled += missing - int(out[col].isna().sum())
    return _result(df, out, f"Filled {filled:,} missing cell(s) using '{strategy}'.")


def drop_duplicates(df: pd.DataFrame, columns: list[str] | None = None, keep: str = "first") -> CleaningResult:
    keep = require_choice(keep, ("first", "last"), "'keep'")
    subset = [find_column(df, c) for c in columns] if columns else None
    out = df.drop_duplicates(subset=subset, keep=keep)
    return _result(df, out, f"Removed {len(df) - len(out):,} duplicate row(s).")


def convert_type(df: pd.DataFrame, column: str, target: str) -> CleaningResult:
    target = require_choice(target, ("numeric", "integer", "datetime", "string", "category"), "target type")
    col = find_column(df, column)
    out = df.copy()
    before_missing = int(out[col].isna().sum())
    if target == "numeric":
        out[col] = to_numeric_safe(out[col])
    elif target == "integer":
        numbers = to_numeric_safe(out[col])
        out[col] = numbers.round().astype("Int64")
    elif target == "datetime":
        out[col] = to_datetime_safe(out[col])
    elif target == "string":
        out[col] = out[col].astype("string").astype(object).where(out[col].notna(), np.nan)
    else:
        out[col] = out[col].astype("category")
    new_missing = int(out[col].isna().sum()) - before_missing
    note = f" {new_missing:,} value(s) could not be converted and became missing." if new_missing > 0 else ""
    return _result(df, out, f"Converted '{col}' to {target}.{note}")


def rename_column(df: pd.DataFrame, column: str, new_name: str) -> CleaningResult:
    col = find_column(df, column)
    new_name = str(new_name).strip()
    if not new_name:
        raise ValidationError("The new column name cannot be empty.")
    if new_name != col and new_name in df.columns:
        raise ValidationError(f"A column named '{new_name}' already exists.")
    return _result(df, df.rename(columns={col: new_name}), f"Renamed '{col}' to '{new_name}'.")


def filter_rows(df: pd.DataFrame, filters: list[dict]) -> CleaningResult:
    if not filters:
        raise ValidationError("At least one filter condition is required.")
    out = apply_filters(df, filters)
    if out.empty:
        raise ToolError("These conditions would remove every row. Please adjust them.")
    return _result(df, out, f"Kept {len(out):,} of {len(df):,} rows matching the conditions.")


def handle_outliers(df: pd.DataFrame, column: str, method: str = "iqr", action: str = "remove") -> CleaningResult:
    method = require_choice(method, ("iqr", "zscore"), "method")
    action = require_choice(action, ("remove", "cap"), "action")
    col = find_column(df, column, "numeric")
    mask = outlier_mask(df[col], method)
    if action == "remove":
        out = df[~mask]
        return _result(df, out, f"Removed {int(mask.sum()):,} outlier row(s) in '{col}' ({method.upper()}).")
    clean = df[col].dropna()
    if method == "iqr":
        low, high = iqr_bounds(clean)
    else:
        low, high = clean.mean() - 3 * clean.std(), clean.mean() + 3 * clean.std()
    out = df.copy()
    capped = out[col].clip(lower=low, upper=high)
    if pdt.is_integer_dtype(out[col]):
        capped = capped.round().astype(out[col].dtype)
    out[col] = capped
    return _result(df, out, f"Capped {int(mask.sum()):,} outlier value(s) in '{col}' to [{low:,.2f}, {high:,.2f}].")


def drop_columns(df: pd.DataFrame, columns: list[str]) -> CleaningResult:
    cols = [find_column(df, c) for c in columns or []]
    if not cols:
        raise ValidationError("Select at least one column to drop.")
    if len(cols) >= df.shape[1]:
        raise ToolError("You cannot drop every column.")
    return _result(df, df.drop(columns=cols), f"Dropped column(s): {', '.join(cols)}.")


_DISPATCH = {
    "drop_missing_rows": drop_missing_rows, "fill_missing": fill_missing, "drop_duplicates": drop_duplicates,
    "convert_type": convert_type, "rename_column": rename_column, "filter_rows": filter_rows,
    "handle_outliers": handle_outliers, "drop_columns": drop_columns,
}


def apply_cleaning(df: pd.DataFrame, operation: str, **params) -> CleaningResult:
    """Run one cleaning operation by name. Use the result for both preview and commit."""
    if operation not in _DISPATCH:
        raise ValidationError(f"Unknown cleaning operation '{operation}'.")
    try:
        return _DISPATCH[operation](df, **params)
    except TypeError as exc:  # wrong/missing parameter names
        raise ValidationError(f"Invalid parameters for '{operation}': {exc}") from exc
