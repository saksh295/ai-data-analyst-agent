"""Central configuration. Values come from environment variables (.env file)."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

APP_NAME = "AI Data Analyst Agent"
ALLOWED_EXTENSIONS = (".csv", ".xlsx", ".xls")


@dataclass(frozen=True)
class Settings:
    """Runtime settings, read from the environment each time get_settings() is called."""

    gemini_api_key: str
    gemini_model: str
    max_upload_mb: int
    max_rows: int
    log_level: str
    log_dir: Path


def _int_env(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, default))
    except (TypeError, ValueError):
        return default


def get_settings() -> Settings:
    return Settings(
        gemini_api_key=os.getenv("GEMINI_API_KEY", "").strip(),
        # "gemini-flash-latest" is an alias that always points to the current Flash model,
        # so the project does not break when Google retires older model names.
        gemini_model=os.getenv("GEMINI_MODEL", "gemini-flash-latest").strip(),
        max_upload_mb=_int_env("MAX_UPLOAD_MB", 50),
        max_rows=_int_env("MAX_ROWS", 1_000_000),
        log_level=os.getenv("LOG_LEVEL", "INFO").upper(),
        log_dir=BASE_DIR / "logs",
    )
