"""Prompt templates and the helpers that build the (minimal) context sent to Gemini.

WHAT IS SENT TO GEMINI
  1. Planning step : the question, column names + dtypes, value ranges, a few example category
                     values (optional), the tool list and the last few questions. NO data rows.
  2. Explaining step: the question and the already-computed result (summary sentence and at most
                     15 rows x 10 columns of the result table).
The full dataset is never uploaded.
"""
from __future__ import annotations

import json

import pandas as pd

from data_processing.preprocessing import column_kind
from tools.base import ToolResult

MAX_TABLE_ROWS = 15
MAX_TABLE_COLS = 10

PLANNER_SYSTEM = """You are the planning module of a data analyst agent.
You never compute numbers yourself. You choose ONE analysis tool and its parameters; Python then
computes the real result. Reply with a single JSON object and nothing else:
{"tool": "<tool name>", "params": {...}}
If the question cannot be answered with the tools, is unrelated to the dataset, or is too vague, reply
{"tool": null, "reply": "<one short clarifying question or explanation>"}.
Rules:
- Use only column names that exist in the schema (exact spelling).
- For follow-ups ("show top 5 instead", "plot this"), reuse the previous tool/params and change what the user asked.
- Use create_visualization only when the user asks to plot, chart or visualise.
- Prefer time_series_analysis for trends over time, group_by_analysis for "which X has the highest Y".
- Filter values must match the example values in the schema."""

EXPLAINER_SYSTEM = """You are a careful data analyst explaining results to a non-technical reader.
Use ONLY the numbers in the provided result; never invent or estimate numbers.
Start with the direct answer, then add at most two short observations. Keep it under 120 words.
Describe patterns as observations. Never claim causation from correlation. Mention caveats
(missing data, partial periods) when relevant. Use simple markdown."""


def build_schema_text(df: pd.DataFrame, include_examples: bool = True) -> str:
    lines = [f"Rows: {len(df):,}; Columns: {df.shape[1]}"]
    for col in df.columns:
        kind = column_kind(df, col)
        detail = ""
        series = df[col].dropna()
        if kind == "numeric" and not series.empty:
            detail = f"range {series.min():g} to {series.max():g}"
        elif kind == "datetime" and not series.empty:
            detail = f"range {series.min():%Y-%m-%d} to {series.max():%Y-%m-%d}"
        elif kind == "categorical":
            unique = int(series.nunique())
            detail = f"{unique} unique"
            if include_examples and unique <= 30:
                values = [str(v)[:40] for v in series.value_counts().head(8).index]
                detail += f"; examples: {', '.join(values)}"
        lines.append(f"- {col} ({kind}, dtype {df[col].dtype}; {detail})")
    return "\n".join(lines)


def build_planner_prompt(question: str, schema_text: str, tools_text: str, history: list[dict]) -> str:
    recent = ""
    if history:
        turns = [f"Q: {h['question']} -> tool={h.get('tool')} params={json.dumps(h.get('params', {}), default=str)}"
                 for h in history[-4:]]
        recent = "\nPrevious turns (oldest first):\n" + "\n".join(turns) + "\n"
    return (f"DATASET SCHEMA\n{schema_text}\n\nTOOLS\n{tools_text}\n{recent}\n"
            f"USER QUESTION: {question}\n\nReturn the JSON object now.")


def result_to_text(result: ToolResult) -> str:
    text = f"Summary: {result.summary}\n"
    if result.table is not None and not result.table.empty:
        table = result.table.iloc[:MAX_TABLE_ROWS, :MAX_TABLE_COLS]
        text += "Result table:\n" + table.to_string(index=False, max_colwidth=30) + "\n"
    return text


def build_explainer_prompt(question: str, tool: str, params: dict, result: ToolResult) -> str:
    return (f"USER QUESTION: {question}\nTOOL USED: {tool} with {json.dumps(params, default=str)}\n"
            f"COMPUTED RESULT (real values from the dataset):\n{result_to_text(result)}\n"
            "Write the answer now.")


def build_narrative_prompt(insights: list[str]) -> str:
    joined = "\n".join(f"- {i}" for i in insights)
    return ("Write a short executive summary (max 150 words) of these verified findings. "
            "Use only these facts; do not add numbers or causes.\n" + joined)
