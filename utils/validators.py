"""Input validation helpers used by the loader, tools and UI."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from config import ALLOWED_EXTENSIONS, get_settings


class ValidationError(ValueError):
    """Raised when user input (file, column name, parameter) is invalid."""


def validate_upload(filename: str, size_bytes: int) -> str:
    """Validate file name/extension/size. Returns the lower-case extension."""
    if not filename:
        raise ValidationError("No file name was provided.")
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise ValidationError(
            f"Unsupported file type '{ext or 'unknown'}'. Please upload a CSV, XLSX or XLS file."
        )
    if size_bytes <= 0:
        raise ValidationError("The uploaded file is empty.")
    limit_mb = get_settings().max_upload_mb
    if size_bytes > limit_mb * 1024 * 1024:
        raise ValidationError(
            f"File is too large ({size_bytes / 1024 / 1024:.1f} MB). The limit is {limit_mb} MB."
        )
    return ext


def validate_dataframe(df: pd.DataFrame | None) -> pd.DataFrame:
    if df is None or not isinstance(df, pd.DataFrame):
        raise ValidationError("No dataset is loaded.")
    if df.empty or df.shape[1] == 0:
        raise ValidationError("The dataset is empty.")
    return df


def require_choice(value: str, allowed: tuple[str, ...] | list[str], label: str) -> str:
    value = str(value).strip().lower()
    if value not in allowed:
        raise ValidationError(f"Invalid {label} '{value}'. Allowed values: {', '.join(allowed)}.")
    return value


def require_positive_int(value, label: str, maximum: int = 100_000) -> int:
    try:
        number = int(value)
    except (TypeError, ValueError):
        raise ValidationError(f"{label} must be a whole number.") from None
    if number < 1 or number > maximum:
        raise ValidationError(f"{label} must be between 1 and {maximum}.")
    return number
