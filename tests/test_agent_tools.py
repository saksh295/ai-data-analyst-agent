import pytest

from agent.ai_agent import DataAnalystAgent
from agent.llm_client import GeminiClient, LLMError, LLMQuotaError, parse_json_text
from agent.tool_router import TOOLS, execute_tool, rule_based_route
from reports.report_generator import generate_pdf_report, to_csv_bytes, to_excel_bytes
from tools.base import ToolError
from tools.visualization_tools import create_visualization
import inspect
import io
from pathlib import Path

import pandas as pd


# ------------------------------------------------------------------ tool selection (offline rules)
@pytest.mark.parametrize("question, tool", [
    ("What is the total revenue?", "calculate"),
    ("Which product has the highest revenue?", "group_by_analysis"),
    ("Show monthly revenue trends", "time_series_analysis"),
    ("Compare this year's revenue with last year's", "time_series_analysis"),
    ("Are there any missing values?", "missing_value_analysis"),
    ("Identify unusual patterns or outliers", "outlier_detection"),
    ("Is revenue correlated with quantity?", "correlation_analysis"),
    ("Plot revenue by product", "create_visualization"),
    ("Give me a summary of the important findings", "key_insights"),
    ("How many rows and columns are there?", "dataset_summary"),
    ("List rows where region is North sorted by revenue", "filter_and_sort"),
])
def test_rule_based_tool_selection(sales_df, question, tool):
    assert rule_based_route(question, sales_df)[0] == tool


def test_follow_up_top_n_and_plot_this(sales_df):
    agent = DataAnalystAgent(sales_df)
    first = agent.ask("Which product has the highest revenue?")
    assert len(first.table) == sales_df["product"].nunique()
    second = agent.ask("Show the top 3 instead")
    assert second.tool == "group_by_analysis" and len(second.table) == 3
    third = agent.ask("Plot this")
    assert third.tool == "create_visualization" and third.figure is not None


def test_agent_answers_match_pandas(sales_df):
    agent = DataAnalystAgent(sales_df)
    expected = sales_df["revenue"].sum()
    result = agent.ask("What is the total revenue?")
    assert f"{expected:,.2f}" in result.text
    best = sales_df.groupby("region")["profit"].sum().idxmax()
    assert best in agent.ask("Which region has the highest profit?").text


def test_registered_parameters_match_function_signatures():
    for spec in TOOLS.values():
        accepted = set(inspect.signature(spec.func).parameters) - {"df"}
        assert set(spec.parameters) == accepted, spec.name


# ------------------------------------------------------------------ safety / invalid input
def test_execute_tool_rejects_unknown_tool(sales_df):
    with pytest.raises(ToolError, match="Unknown tool"):
        execute_tool("exec_python", {"code": "import os"}, sales_df)


def test_execute_tool_drops_unknown_params_and_never_runs_code(sales_df):
    res = execute_tool("calculate", {"column": "revenue", "operation": "sum", "code": "__import__('os').system('x')"}, sales_df)
    assert res.data["value"] == pytest.approx(sales_df["revenue"].sum())


def test_execute_tool_converts_validation_errors(sales_df):
    with pytest.raises(ToolError):
        execute_tool("group_by_analysis", {"group_by": "does_not_exist"}, sales_df)
    with pytest.raises(ToolError):
        execute_tool("calculate", {"column": "revenue", "operation": "sum"}, None)
    with pytest.raises(ToolError):
        execute_tool("calculate", "not a dict", sales_df)


def test_agent_handles_empty_and_oversized_questions(sales_df):
    agent = DataAnalystAgent(sales_df)
    assert agent.ask("   ").is_error
    assert agent.ask("x" * 5000).is_error


def test_agent_reports_tool_errors_gracefully():
    df = pd.DataFrame({"name": ["a", "b"], "city": ["x", "y"]})
    response = DataAnalystAgent(df).ask("Show monthly trends")
    assert response.is_error and "date" in response.text.lower()


# ------------------------------------------------------------------ charts
@pytest.mark.parametrize("params", [
    {"chart_type": "bar", "x": "product", "y": "revenue"},
    {"chart_type": "line", "x": "order_date", "y": "revenue", "freq": "month"},
    {"chart_type": "pie", "x": "region", "y": "revenue"},
    {"chart_type": "histogram", "x": "revenue"},
    {"chart_type": "scatter", "x": "quantity", "y": "revenue"},
    {"chart_type": "box", "y": "revenue", "x": "product"},
    {"chart_type": "heatmap"},
    {"chart_type": "bar", "x": "product", "agg": "count"},
])
def test_chart_generation(sales_df, params):
    result = create_visualization(sales_df, **params)
    assert result.figure is not None and len(result.figure.data) >= 1


def test_chart_values_come_from_pandas(small_df):
    result = create_visualization(small_df, "bar", x="product", y="revenue")
    values = dict(zip(result.table["product"], result.table.iloc[:, -1]))
    assert values == {"A": 250.0, "B": 450.0, "C": 300.0}


def test_chart_invalid_inputs(sales_df):
    with pytest.raises(Exception):
        create_visualization(sales_df, "radar")
    with pytest.raises(Exception):
        create_visualization(sales_df, "histogram", x="product")
    with pytest.raises(Exception):
        create_visualization(sales_df, "scatter", x="revenue", y="missing_col")


# ------------------------------------------------------------------ LLM integration with a fake client
class FakeLLM:
    is_configured = True
    model = "fake"

    def __init__(self, plan=None, text="LLM explanation", error=None):
        self.plan, self.text, self.error, self.calls = plan, text, error, 0

    def generate_json(self, prompt, system=None):
        self.calls += 1
        if self.error:
            raise self.error
        assert "revenue" in prompt and "DATASET SCHEMA" in prompt
        return self.plan

    def generate_text(self, prompt, system=None):
        if self.error:
            raise self.error
        assert "COMPUTED RESULT" in prompt
        return self.text


def test_agent_uses_llm_plan_but_python_numbers(sales_df):
    llm = FakeLLM({"tool": "calculate", "params": {"column": "revenue", "operation": "sum"}})
    response = DataAnalystAgent(sales_df, llm).ask("total revenue please")
    assert response.used_llm and response.text == "LLM explanation" and response.tool == "calculate"


def test_agent_does_not_send_rows_to_planner(sales_df):
    seen = {}

    class Spy(FakeLLM):
        def generate_json(self, prompt, system=None):
            seen["prompt"] = prompt
            return self.plan

    Spy({"tool": "dataset_summary", "params": {}}).generate_json  # noqa: B018
    agent = DataAnalystAgent(sales_df, Spy({"tool": "dataset_summary", "params": {}}))
    agent.ask("describe the data")
    assert str(sales_df["order_id"].iloc[0]) not in seen["prompt"].split("USER QUESTION")[0].replace("Rows:", "")


def test_quota_error_falls_back_to_rules_and_disables_llm(sales_df):
    llm = FakeLLM(error=LLMQuotaError("Gemini quota or rate limit reached."))
    agent = DataAnalystAgent(sales_df, llm)
    response = agent.ask("What is the total revenue?")
    assert not response.used_llm and "quota" in response.warning.lower() and "revenue" in response.text
    agent.ask("How many rows?")
    assert llm.calls == 1  # not retried after quota is exhausted
    assert agent.llm_status()[0] == "disabled"


def test_bad_llm_plan_falls_back(sales_df):
    for plan in ({"tool": "hack", "params": {}}, {"tool": "calculate", "params": "x"}, {"tool": None}):
        response = DataAnalystAgent(sales_df, FakeLLM(plan)).ask("What is the total revenue?")
        assert not response.is_error and "revenue" in response.text


def test_llm_clarifying_reply(sales_df):
    response = DataAnalystAgent(sales_df, FakeLLM({"tool": None, "reply": "Which column?"})).ask("hmm")
    assert response.text == "Which column?" and response.tool is None


def test_llm_wrong_columns_recovered_by_rules(sales_df):
    llm = FakeLLM({"tool": "group_by_analysis", "params": {"group_by": "nonexistent"}})
    response = DataAnalystAgent(sales_df, llm).ask("Which product has the highest revenue?")
    assert not response.is_error and response.tool == "group_by_analysis" and not response.used_llm


def test_gemini_client_without_key():
    client = GeminiClient(api_key="")
    assert not client.is_configured
    with pytest.raises(LLMError, match="API key"):
        client.generate_text("hi")


def test_parse_json_text():
    assert parse_json_text('```json\n{"tool": "x"}\n```') == {"tool": "x"}
    assert parse_json_text('Sure! {"a": 1} done') == {"a": 1}
    with pytest.raises(LLMError):
        parse_json_text("no json here")
    with pytest.raises(LLMError):
        parse_json_text("[1, 2]")


# ------------------------------------------------------------------ reports
def test_csv_and_excel_exports_round_trip(small_df):
    assert pd.read_csv(io.BytesIO(to_csv_bytes(small_df))).shape == small_df.shape
    assert pd.read_excel(io.BytesIO(to_excel_bytes(small_df))).shape == small_df.shape


def test_pdf_report_is_valid(sales_df):
    pdf = generate_pdf_report(sales_df, "sales – “demo”.csv")  # non-Latin-1 characters must not crash
    assert pdf[:5] == b"%PDF-" and len(pdf) > 5000


def test_pdf_report_text_only_dataset():
    df = pd.DataFrame({"a": ["x", "y"], "b": ["p", "q"]})
    assert generate_pdf_report(df, "text.csv")[:5] == b"%PDF-"


# ------------------------------------------------------------------ full UI smoke test (no API key needed)
def test_streamlit_app_end_to_end():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(Path(__file__).resolve().parent.parent / "app.py"), default_timeout=90).run()
    assert not at.exception
    next(b for b in at.sidebar.button if "sample" in b.label).click().run()
    assert not at.exception
    radio = at.sidebar.radio[0]
    for page in radio.options:
        radio.set_value(page).run()
        assert not at.exception, page
    radio.set_value("💬 AI Chat").run()
    at.session_state["pending_q"] = "What is the total revenue?"
    at.run()
    assert not at.exception
    assert any("revenue" in m["content"] for m in at.session_state["messages"] if m["role"] == "assistant")
