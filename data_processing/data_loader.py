"""Load CSV / Excel uploads safely into a clean DataFrame."""
from __future__ import annotations

import io
from pathlib import Path
from typing import BinaryIO

import pandas as pd

from config import get_settings
from data_processing.preprocessing import auto_convert_types
from utils.logger import get_logger
from utils.validators import ValidationError, validate_upload

logger = get_logger("data_loader")


class DataLoadError(ValueError):
    """Raised when a file cannot be parsed into a usable table."""


def _read_bytes(source: bytes | bytearray | BinaryIO | str | Path) -> bytes:
    if isinstance(source, (bytes, bytearray)):
        return bytes(source)
    if isinstance(source, (str, Path)):
        return Path(source).read_bytes()
    if hasattr(source, "getvalue"):
        return source.getvalue()
    data = source.read()
    if hasattr(source, "seek"):
        source.seek(0)
    return data


def _detect_delimiter(text_head: str) -> str:
    first_line = text_head.splitlines()[0] if text_head.splitlines() else ""
    counts = {d: first_line.count(d) for d in [",", ";", "\t", "|"]}
    best = max(counts, key=counts.get)
    return best if counts[best] > 0 else ","


def _read_csv(data: bytes) -> pd.DataFrame:
    last_error: Exception | None = None
    for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            head = data[:5000].decode(encoding, errors="strict")
        except UnicodeDecodeError as exc:
            last_error = exc
            continue
        try:
            return pd.read_csv(io.BytesIO(data), sep=_detect_delimiter(head), encoding=encoding)
        except UnicodeDecodeError as exc:
            last_error = exc
        except (pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
            raise DataLoadError(f"The CSV file could not be parsed: {exc}") from exc
    raise DataLoadError(f"Could not decode the CSV file ({last_error}).")


def _read_excel(data: bytes, ext: str) -> pd.DataFrame:
    engine = "openpyxl" if ext == ".xlsx" else "xlrd"
    try:
        return pd.read_excel(io.BytesIO(data), engine=engine)
    except ImportError as exc:
        raise DataLoadError(f"Missing library for {ext} files: {exc}") from exc
    except Exception as exc:  # corrupt / password-protected / wrong format
        raise DataLoadError(f"The Excel file could not be read ({exc}). Is it corrupted or password protected?") from exc


def clean_column_names(df: pd.DataFrame) -> pd.DataFrame:
    """Strip whitespace, replace blanks and make duplicate names unique."""
    seen: dict[str, int] = {}
    names = []
    for i, col in enumerate(df.columns):
        name = str(col).strip() or f"column_{i + 1}"
        if name.lower().startswith("unnamed:"):
            name = f"column_{i + 1}"
        if name in seen:
            seen[name] += 1
            name = f"{name}_{seen[name]}"
        else:
            seen[name] = 0
        names.append(name)
    out = df.copy()
    out.columns = names
    return out


def load_dataframe(source, filename: str) -> pd.DataFrame:
    """Validate and parse an uploaded file. Raises ValidationError / DataLoadError."""
    data = _read_bytes(source)
    ext = validate_upload(filename, len(data))
    logger.info("Loading %s (%d bytes)", filename, len(data))

    df = _read_csv(data) if ext == ".csv" else _read_excel(data, ext)
    df = df.dropna(axis=0, how="all").dropna(axis=1, how="all").reset_index(drop=True)
    if df.empty or df.shape[1] == 0:
        raise DataLoadError("The file contains no usable data.")
    max_rows = get_settings().max_rows
    if len(df) > max_rows:
        raise ValidationError(f"The dataset has {len(df):,} rows; the limit is {max_rows:,}.")
    df = auto_convert_types(clean_column_names(df))
    logger.info("Loaded dataset with %d rows x %d columns", *df.shape)
    return df
