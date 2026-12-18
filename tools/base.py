"""Shared result and error types for all analysis tools."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pandas as pd


class ToolError(Exception):
    """A tool could not complete (bad parameters, missing columns, no data...)."""


@dataclass
class ToolResult:
    """What every tool returns. `summary` is built from real computed numbers."""

    tool: str
    summary: str
    table: pd.DataFrame | None = None
    figure: Any | None = None
    data: dict = field(default_factory=dict)


def fmt_num(value) -> str:
    """Human-friendly number formatting used in all tool summaries."""
    try:
        if value is None or (isinstance(value, float) and value != value):
            return "n/a"
        if float(value).is_integer() and abs(float(value)) < 1e15:
            return f"{int(value):,}"
        return f"{float(value):,.2f}"
    except (TypeError, ValueError):
        return str(value)
