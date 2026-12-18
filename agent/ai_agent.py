"""The agent: plan (Gemini or rules) -> execute validated tool -> explain with real numbers."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from agent.llm_client import GeminiClient, LLMError, LLMQuotaError, LLMUnavailableError
from agent.prompts import (
    EXPLAINER_SYSTEM, PLANNER_SYSTEM, build_explainer_prompt, build_narrative_prompt, build_planner_prompt,
    build_schema_text,
)
from agent.tool_router import TOOLS, execute_tool, rule_based_route, tool_catalog_text
from tools.base import ToolError
from utils.logger import get_logger

logger = get_logger("agent")
MAX_QUESTION_CHARS = 1000


@dataclass
class AgentResponse:
    text: str
    tool: str | None = None
    params: dict = field(default_factory=dict)
    table: pd.DataFrame | None = None
    figure: Any | None = None
    used_llm: bool = False
    warning: str | None = None
    is_error: bool = False


class DataAnalystAgent:
    def __init__(self, df: pd.DataFrame, llm: GeminiClient | None = None, share_category_examples: bool = True):
        self.df = df
        self.llm = llm
        self.share_category_examples = share_category_examples
        self.history: list[dict] = []
        self._llm_disabled_reason: str | None = None

    # ------------------------------------------------------------------ state
    def set_dataframe(self, df: pd.DataFrame) -> None:
        """Called after cleaning so answers always use the current working data."""
        self.df = df

    def reset_conversation(self) -> None:
        self.history.clear()

    def llm_status(self) -> tuple[str, str]:
        """Return (state, message); state is ready | no_key | disabled."""
        if self.llm is None or not self.llm.is_configured:
            return "no_key", "No Gemini API key - using built-in analysis rules."
        if self._llm_disabled_reason:
            return "disabled", self._llm_disabled_reason
        return "ready", f"Gemini connected ({self.llm.model})"

    def _llm_usable(self) -> bool:
        return self.llm is not None and self.llm.is_configured and self._llm_disabled_reason is None

    def _handle_llm_error(self, exc: LLMError) -> str:
        if isinstance(exc, (LLMQuotaError, LLMUnavailableError)):
            self._llm_disabled_reason = str(exc)  # stop retrying for this session
        logger.warning("LLM unavailable: %s", exc)
        return f"{exc} Using built-in analysis rules instead."

    # ------------------------------------------------------------------ planning
    def _plan_with_llm(self, question: str) -> dict:
        prompt = build_planner_prompt(question, build_schema_text(self.df, self.share_category_examples),
                                      tool_catalog_text(), self.history)
        plan = self.llm.generate_json(prompt, system=PLANNER_SYSTEM)
        tool = plan.get("tool")
        if tool is None:
            reply = str(plan.get("reply") or "").strip()
            if not reply:
                raise LLMError("The model returned an empty plan.")
            return {"tool": None, "reply": reply}
        if tool not in TOOLS:
            raise LLMError(f"The model chose an unknown tool '{tool}'.")
        params = plan.get("params") or {}
        if not isinstance(params, dict):
            raise LLMError("The model returned invalid parameters.")
        return {"tool": tool, "params": params}

    def _plan_with_rules(self, question: str) -> dict:
        tool, params = rule_based_route(question, self.df, self.history[-1] if self.history else None)
        return {"tool": tool, "params": params}

    # ------------------------------------------------------------------ main entry
    def ask(self, question: str) -> AgentResponse:
        question = (question or "").strip()
        if not question:
            return AgentResponse("Please type a question about your data.", is_error=True)
        if len(question) > MAX_QUESTION_CHARS:
            return AgentResponse(f"Questions are limited to {MAX_QUESTION_CHARS} characters.", is_error=True)

        plan, used_llm, warning = None, False, None
        if self._llm_usable():
            try:
                plan, used_llm = self._plan_with_llm(question), True
            except LLMError as exc:
                warning = self._handle_llm_error(exc)
        elif self.llm is not None and self.llm.is_configured and self._llm_disabled_reason:
            warning = f"{self._llm_disabled_reason} Using built-in analysis rules instead."
        if plan is None:
            plan = self._plan_with_rules(question)

        if plan["tool"] is None:  # the model asked a clarifying question
            self._remember(question, None, {}, plan["reply"])
            return AgentResponse(plan["reply"], used_llm=used_llm, warning=warning)

        result = None
        try:
            result = execute_tool(plan["tool"], plan["params"], self.df)
        except ToolError as exc:
            if used_llm:  # the LLM's parameters may have been wrong; try the deterministic router once
                logger.info("LLM plan failed (%s); retrying with rules", exc)
                fallback = self._plan_with_rules(question)
                try:
                    result = execute_tool(fallback["tool"], fallback["params"], self.df)
                    plan, used_llm = fallback, False
                except ToolError:
                    pass
            if result is None:
                self._remember(question, plan["tool"], plan["params"], f"error: {exc}")
                return AgentResponse(f"I couldn't complete that analysis: {exc}", plan["tool"], plan["params"],
                                     warning=warning, is_error=True)

        text = result.summary
        if used_llm:
            try:
                text = self.llm.generate_text(build_explainer_prompt(question, plan["tool"], plan["params"], result),
                                              system=EXPLAINER_SYSTEM)
            except LLMError as exc:
                warning = self._handle_llm_error(exc)
                text = result.summary
        self._remember(question, plan["tool"], plan["params"], result.summary)
        return AgentResponse(text, plan["tool"], plan["params"], result.table, result.figure, used_llm, warning)

    def narrate_insights(self, insights: list[str]) -> tuple[str, str | None]:
        """Optional Gemini-written executive summary of rule-computed insights. Returns (text, warning)."""
        fallback = "\n".join(f"- {i}" for i in insights)
        if not self._llm_usable():
            return fallback, "Gemini is not available; showing the computed insights."
        try:
            return self.llm.generate_text(build_narrative_prompt(insights), system=EXPLAINER_SYSTEM), None
        except LLMError as exc:
            return fallback, self._handle_llm_error(exc)

    def _remember(self, question: str, tool: str | None, params: dict, summary: str) -> None:
        self.history.append({"question": question, "tool": tool, "params": params, "summary": summary[:300]})
        del self.history[:-20]
