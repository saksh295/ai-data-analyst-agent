"""AI-Powered Data Analyst Agent - Streamlit application.  Run with:  streamlit run app.py"""
from __future__ import annotations

import html

import pandas as pd
import streamlit as st

from agent.ai_agent import DataAnalystAgent
from agent.llm_client import GeminiClient
from agent.tool_router import execute_tool
from config import APP_NAME, get_settings
from data_processing import eda
from data_processing.data_loader import DataLoadError, load_dataframe
from data_processing.preprocessing import (
    categorical_columns, guess_category_column, guess_date_column, guess_measure_column,
    numeric_columns,
)
from data_processing.sample_data import make_sales_sample
from reports.report_generator import generate_pdf_report, insights_to_markdown, to_csv_bytes, to_excel_bytes
from tools.base import ToolError
from tools.cleaning_tools import CLEANING_OPERATIONS, apply_cleaning
from tools.outlier_tools import detect_outliers
from utils.logger import get_logger
from utils.session_manager import SessionManager
from utils.validators import ValidationError
from visualization import charts

logger = get_logger("app")
st.set_page_config(page_title=APP_NAME, page_icon="📊", layout="wide", initial_sidebar_state="expanded")

CSS = """
<style>
html, body, [class*="css"] { font-family: 'Inter', 'Segoe UI', sans-serif; }
.block-container { padding-top: 2rem; max-width: 1300px; }
[data-testid="stSidebar"] { background: linear-gradient(180deg, #1e1b4b 0%, #312e81 100%); }
[data-testid="stSidebar"] * { color: #e0e7ff !important; }
[data-testid="stSidebar"] [data-testid="stFileUploader"] section { background: rgba(255,255,255,.08); }
.brand { font-size: 1.35rem; font-weight: 700; margin-bottom: .2rem; }
.brand-sub { font-size: .8rem; opacity: .8; margin-bottom: 1rem; }
.kpi { background: #fff; border: 1px solid #e5e7eb; border-radius: 14px; padding: 1rem 1.2rem;
       box-shadow: 0 1px 3px rgba(0,0,0,.05); }
.kpi .label { color: #6b7280; font-size: .78rem; text-transform: uppercase; letter-spacing: .04em; }
.kpi .value { color: #111827; font-size: 1.6rem; font-weight: 700; margin-top: .15rem; }
.feature { background: #f5f3ff; border-radius: 14px; padding: 1.1rem; height: 100%; }
.feature h4 { margin: 0 0 .3rem 0; color: #4338ca; }
.pill { display:inline-block; padding: .15rem .6rem; border-radius: 999px; font-size: .75rem; font-weight: 600; }
.pill-ok { background:#dcfce7; color:#166534 !important; } .pill-warn { background:#fef3c7; color:#92400e !important; }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

PAGES = ["🏠 Overview", "🔍 Automated EDA", "📈 Visualizations", "💬 AI Chat", "🧹 Data Cleaning", "📄 Reports"]
state = st.session_state
session = SessionManager(state)


# ------------------------------------------------------------------ helpers
@st.cache_resource
def get_llm() -> GeminiClient:
    return GeminiClient()


@st.cache_data(show_spinner="Running exploratory analysis...")
def cached_eda(df: pd.DataFrame) -> dict:
    return eda.run_eda(df)


def kpi(label: str, value: str) -> str:
    return f'<div class="kpi"><div class="label">{html.escape(label)}</div><div class="value">{html.escape(value)}</div></div>'


def kpi_row(items: list[tuple[str, str]]) -> None:
    for col, (label, value) in zip(st.columns(len(items)), items):
        col.markdown(kpi(label, value), unsafe_allow_html=True)


def new_dataset(df: pd.DataFrame, name: str) -> None:
    session.load_dataset(df, name)
    state["agent"] = DataAnalystAgent(df, get_llm(), share_category_examples=state.get("share_examples", True))
    state.pop("clean_preview", None)
    state.pop("pdf_bytes", None)
    state.pop("ai_summary", None)


def get_agent() -> DataAnalystAgent:
    agent = state.get("agent")
    if agent is None:
        agent = DataAnalystAgent(session.working_df, get_llm())
        state["agent"] = agent
    agent.set_dataframe(session.working_df)
    agent.share_category_examples = state.get("share_examples", True)
    return agent


def show_figure(fig, key: str) -> None:
    st.plotly_chart(fig, key=key, width="stretch")


def pretty(df: pd.DataFrame) -> pd.DataFrame:
    """Plain display copy: avoids Arrow/Streamlit issues with mixed-type object columns."""
    out = df.copy()
    for col in out.columns:
        if out[col].dtype == object:
            out[col] = out[col].astype(str)
    return out


# ------------------------------------------------------------------ sidebar
def render_sidebar() -> str:
    with st.sidebar:
        st.markdown(f'<div class="brand">📊 {html.escape(APP_NAME)}</div>'
                    '<div class="brand-sub">Ask questions. Get answers grounded in your data.</div>', unsafe_allow_html=True)
        uploaded = st.file_uploader("Upload dataset", type=["csv", "xlsx", "xls"], help="CSV or Excel, up to "
                                    f"{get_settings().max_upload_mb} MB")
        if uploaded is not None:
            key = f"{uploaded.name}:{uploaded.size}"
            if state.get("upload_key") != key:
                state["upload_key"] = key
                state["upload_error"] = None
                try:
                    with st.spinner("Reading file..."):
                        new_dataset(load_dataframe(uploaded.getvalue(), uploaded.name), uploaded.name)
                except (ValidationError, DataLoadError) as exc:
                    state["upload_error"] = str(exc)
                except Exception as exc:  # never show a stack trace to the user
                    logger.exception("Unexpected upload failure")
                    state["upload_error"] = f"Unexpected error while reading the file: {type(exc).__name__}"
        if state.get("upload_error"):
            st.error(state["upload_error"])
        if st.button("Load sample sales data", width="stretch"):
            new_dataset(make_sales_sample(), "sample_sales_data.csv")
            state["upload_key"] = None
            st.rerun()

        if session.has_data:
            df = session.working_df
            st.markdown("---")
            st.markdown(f"**{html.escape(session.dataset_name or '')}**")
            size_mb = df.memory_usage(deep=True).sum() / 1024 / 1024
            st.caption(f"{len(df):,} rows × {df.shape[1]} columns · {size_mb:.2f} MB")
            if session.is_modified:
                st.markdown('<span class="pill pill-warn">modified by cleaning</span>', unsafe_allow_html=True)

        st.markdown("---")
        page = st.radio("Navigation", PAGES, label_visibility="collapsed")
        st.markdown("---")
        agent = state.get("agent") or DataAnalystAgent(pd.DataFrame({"x": [1]}), get_llm())
        status, message = agent.llm_status()
        pill = "pill-ok" if status == "ready" else "pill-warn"
        st.markdown(f'<span class="pill {pill}">{"AI online" if status == "ready" else "AI offline"}</span>',
                    unsafe_allow_html=True)
        st.caption(message)
        st.toggle("Share example category values with Gemini", value=True, key="share_examples",
                  help="Lets Gemini use real values (e.g. 'North') in filters. No data rows are ever sent.")
        with st.expander("What is sent to Gemini?"):
            st.caption("**Planning:** your question, column names/types, value ranges, a few example category values "
                       "(optional) and your last few questions.\n\n**Explaining:** the question plus the already-computed "
                       "result (a sentence and at most 15 rows × 10 columns).\n\n**Never sent:** the full dataset, "
                       "your API key (it stays on the server), or any code to execute.")
    return page


# ------------------------------------------------------------------ pages
def page_overview() -> None:
    if not session.has_data:
        st.title("Welcome 👋")
        st.write("Upload a CSV or Excel file in the sidebar - or load the sample data - then explore it with an AI analyst "
                 "that **calculates real answers with Pandas** instead of guessing.")
        cols = st.columns(4)
        cards = [("Automated EDA", "Statistics, missing values, duplicates, correlations and outliers in one dashboard."),
                 ("Chat with your data", "Ask in plain English. Gemini picks the tool; Python does the math."),
                 ("Clean safely", "Preview every cleaning step, undo it, or reset to the original upload."),
                 ("Export", "Download cleaned CSV/Excel and a PDF summary report.")]
        for col, (title, text) in zip(cols, cards):
            col.markdown(f'<div class="feature"><h4>{title}</h4><p>{text}</p></div>', unsafe_allow_html=True)
        return

    df = session.working_df
    ov = eda.dataset_overview(df)
    st.title("Dataset overview")
    kpi_row([("Rows", f"{ov['rows']:,}"), ("Columns", str(ov["columns"])), ("Missing cells", f"{ov['missing_pct']}%"),
             ("Duplicate rows", f"{ov['duplicate_rows']:,}"), ("Numeric columns", str(ov["numeric_columns"]))])
    measure = guess_measure_column(df)
    if measure:
        st.write("")
        s = df[measure]
        kpi_row([(f"Total {measure}", f"{s.sum():,.2f}"), (f"Average {measure}", f"{s.mean():,.2f}"),
                 (f"Median {measure}", f"{s.median():,.2f}"), (f"Max {measure}", f"{s.max():,.2f}")])

    st.subheader("Preview")
    st.dataframe(pretty(df.head(100)), width="stretch")
    left, right = st.columns(2)
    with left:
        st.subheader("Columns and data types")
        st.dataframe(pretty(eda.column_info(df)), width="stretch", hide_index=True)
    with right:
        st.subheader("Quick charts")
        category, date_col = guess_category_column(df), guess_date_column(df)
        shown = False
        for params in ([{"chart_type": "line", "x": date_col, "y": measure}] if date_col and measure else []) + \
                      ([{"chart_type": "bar", "x": category, "y": measure}] if category and measure else []):
            try:
                result = execute_tool("create_visualization", params, df)
                show_figure(result.figure, f"overview_{params['chart_type']}")
                shown = True
            except ToolError as exc:
                st.info(str(exc))
        if not shown:
            st.info("Quick charts need a numeric column plus a category or date column.")

    st.subheader("Key insights")
    st.caption("Calculated from your data. Observations only - they describe patterns, not causes.")
    insights = eda.generate_insights(df)
    for item in insights:
        st.markdown(f"- {item}")
    if st.button("✨ Write an AI summary of these insights"):
        with st.spinner("Asking Gemini..."):
            text, warning = get_agent().narrate_insights(insights)
        state["ai_summary"] = text
        if warning:
            st.warning(warning)
    if state.get("ai_summary"):
        st.info(state["ai_summary"])


def page_eda() -> None:
    st.title("Automated exploratory data analysis")
    if not session.has_data:
        st.info("Upload a dataset to see the analysis.")
        return
    df = session.working_df
    report = cached_eda(df)
    tabs = st.tabs(["Statistics", "Missing values", "Duplicates", "Categorical", "Correlation", "Outliers", "Distributions"])
    with tabs[0]:
        if report["descriptive"].empty:
            st.info("No numeric columns.")
        else:
            st.dataframe(report["descriptive"], width="stretch", hide_index=True)
    with tabs[1]:
        if report["missing"].empty:
            st.success("No missing values.")
        else:
            st.dataframe(report["missing"], width="stretch", hide_index=True)
            show_figure(charts.bar_chart(report["missing"], "column", "missing_pct", "Missing values (%)"), "eda_missing")
    with tabs[2]:
        dup = report["duplicates"]
        st.metric("Duplicate rows", f"{dup['count']:,}", f"{dup['pct']}% of rows", delta_color="off")
        if dup["count"]:
            st.dataframe(pretty(dup["examples"]), width="stretch")
    with tabs[3]:
        if report["categorical"].empty:
            st.info("No categorical columns.")
        else:
            st.dataframe(report["categorical"], width="stretch", hide_index=True)
    with tabs[4]:
        if report["correlation"] is None:
            st.info("At least two numeric columns are needed.")
        else:
            show_figure(charts.correlation_heatmap(report["correlation"]), "eda_corr")
            if not report["strong_correlations"].empty:
                st.dataframe(report["strong_correlations"], width="stretch", hide_index=True)
            st.caption("Correlation does not imply causation.")
    with tabs[5]:
        method = st.selectbox("Method", ["iqr", "zscore", "isolation_forest"], key="eda_outlier_method")
        nums = numeric_columns(df)
        if not nums:
            st.info("No numeric columns.")
        else:
            st.dataframe(detect_outliers(df, None, method).table, width="stretch", hide_index=True)
            column = st.selectbox("Inspect a column", nums, key="eda_outlier_col")
            res = detect_outliers(df, column, method)
            st.write(res.summary)
            show_figure(res.figure, "eda_outlier_box")
            if res.table is not None and not res.table.empty:
                st.dataframe(pretty(res.table), width="stretch")
    with tabs[6]:
        nums = numeric_columns(df)
        if not nums:
            st.info("No numeric columns.")
        else:
            st.dataframe(report["distributions"], width="stretch", hide_index=True)
            col = st.selectbox("Plot a column", nums, key="eda_dist_col")
            show_figure(charts.histogram(df, col, 30, f"Distribution of {col}"), "eda_hist")


def page_visualizations() -> None:
    st.title("Visualizations")
    if not session.has_data:
        st.info("Upload a dataset first.")
        return
    df = session.working_df
    all_cols = ["(auto)"] + list(df.columns)
    c1, c2, c3, c4 = st.columns(4)
    chart_type = c1.selectbox("Chart type", ["bar", "line", "pie", "histogram", "scatter", "box", "heatmap"])
    x = c2.selectbox("X / category", all_cols)
    y = c3.selectbox("Y / value", ["(auto)"] + numeric_columns(df))
    agg = c4.selectbox("Aggregation", ["sum", "mean", "median", "min", "max", "count"])
    c5, c6, c7 = st.columns(3)
    color = c5.selectbox("Color / group (optional)", ["(none)"] + categorical_columns(df))
    freq = c6.selectbox("Time grouping", ["month", "week", "day", "quarter", "year"])
    top_n = c7.number_input("Top N (0 = default)", min_value=0, max_value=100, value=0)
    params = {"chart_type": chart_type, "agg": agg, "freq": freq,
              "x": None if x == "(auto)" else x, "y": None if y == "(auto)" else y,
              "color": None if color == "(none)" else color, "top_n": int(top_n) or None}
    try:
        result = execute_tool("create_visualization", params, df)
        st.write(result.summary)
        show_figure(result.figure, "viz_main")
        if result.table is not None:
            with st.expander("Data behind the chart"):
                st.dataframe(pretty(result.table), width="stretch")
    except ToolError as exc:
        st.warning(str(exc))


def render_message(msg: dict, idx: int) -> None:
    with st.chat_message(msg["role"]):
        if msg.get("warning"):
            st.warning(msg["warning"])
        (st.error if msg.get("is_error") else st.markdown)(msg["content"])
        if msg.get("figure") is not None:
            show_figure(msg["figure"], f"chat_fig_{idx}")
        table = msg.get("table")
        if table is not None and not table.empty:
            st.dataframe(pretty(table.head(200)), width="stretch")
        if msg.get("tool"):
            st.caption(f"Tool used: `{msg['tool']}`" + (" · planned by Gemini" if msg.get("used_llm") else " · built-in rules"))


def suggested_questions(df: pd.DataFrame) -> list[str]:
    measure, category, date_col = guess_measure_column(df), guess_category_column(df), guess_date_column(df)
    out = []
    if measure:
        out.append(f"What is the total {measure}?")
    if measure and category:
        out.append(f"Which {category} has the highest {measure}?")
    if measure and date_col:
        out.append(f"Show monthly {measure} trends")
    out += ["Are there any missing values?", "Identify unusual patterns or outliers", "Summarize the key findings"]
    return out[:6]


def page_chat() -> None:
    st.title("AI data analyst")
    if not session.has_data:
        st.info("Upload a dataset to start chatting.")
        return
    agent = get_agent()
    status, message = agent.llm_status()
    if status != "ready":
        st.warning(f"{message} Basic questions still work (totals, group-by, trends, missing values, outliers, charts).")
    st.caption("Try a suggestion or type your own. Follow-ups like “show the top 5 instead” or “plot this” are supported.")
    for col, question in zip(st.columns(3), suggested_questions(session.working_df)[:3]):
        col.button(question, key=f"sugg_{question}", width="stretch", on_click=state.__setitem__, args=("pending_q", question))
    for col, question in zip(st.columns(3), suggested_questions(session.working_df)[3:6]):
        col.button(question, key=f"sugg_{question}", width="stretch", on_click=state.__setitem__, args=("pending_q", question))

    for i, msg in enumerate(session.messages):
        render_message(msg, i)

    question = st.chat_input("Ask a question about your data...") or state.pop("pending_q", None)
    if question:
        session.add_message("user", question)
        render_message(session.messages[-1], len(session.messages) - 1)
        with st.chat_message("assistant"):
            with st.spinner("Analysing your data..."):
                response = agent.ask(question)
        session.add_message("assistant", response.text, table=response.table, figure=response.figure, tool=response.tool,
                            used_llm=response.used_llm, warning=response.warning, is_error=response.is_error)
        st.rerun()
    if session.messages and st.button("Clear conversation"):
        session.clear_chat()
        agent.reset_conversation()
        st.rerun()


def _clean_form(df: pd.DataFrame, op: str) -> dict:
    cols = list(df.columns)
    if op == "drop_missing_rows":
        return {"columns": st.multiselect("Only consider these columns (empty = all)", cols) or None,
                "how": st.selectbox("Remove row if", ["any", "all"], format_func=lambda h: f"{h} selected values are missing")}
    if op == "fill_missing":
        column = st.selectbox("Column", ["(all columns with missing values)"] + cols)
        strategy = st.selectbox("Strategy", ["median", "mean", "mode", "constant", "ffill", "bfill"])
        value = st.text_input("Constant value") if strategy == "constant" else None
        return {"column": None if column.startswith("(") else column, "strategy": strategy, "value": value}
    if op == "drop_duplicates":
        return {"columns": st.multiselect("Compare only these columns (empty = whole row)", cols) or None,
                "keep": st.selectbox("Keep", ["first", "last"])}
    if op == "convert_type":
        return {"column": st.selectbox("Column", cols), "target": st.selectbox("Convert to", ["numeric", "integer", "datetime", "string", "category"])}
    if op == "rename_column":
        return {"column": st.selectbox("Column", cols), "new_name": st.text_input("New name")}
    if op == "filter_rows":
        column = st.selectbox("Column", cols)
        operator = st.selectbox("Condition", ["eq", "ne", "gt", "gte", "lt", "lte", "contains"])
        return {"filters": [{"column": column, "op": operator, "value": st.text_input("Value")}]}
    if op == "handle_outliers":
        nums = numeric_columns(df)
        return {"column": st.selectbox("Numeric column", nums) if nums else None,
                "method": st.selectbox("Detection method", ["iqr", "zscore"]),
                "action": st.selectbox("Action", ["remove", "cap"])}
    return {"columns": st.multiselect("Columns to drop", cols)}


def page_cleaning() -> None:
    st.title("Data cleaning assistant")
    if not session.has_data:
        st.info("Upload a dataset first.")
        return
    df = session.working_df
    st.caption("Every step is previewed first. Your original upload is always kept and you can undo or reset at any time.")
    op = st.selectbox("Operation", list(CLEANING_OPERATIONS), format_func=CLEANING_OPERATIONS.get)
    params = _clean_form(df, op)

    if st.button("Preview", type="primary"):
        try:
            state["clean_preview"] = {"op": op, "result": apply_cleaning(df, op, **params)}
        except (ToolError, ValidationError) as exc:
            state.pop("clean_preview", None)
            st.error(str(exc))
    preview = state.get("clean_preview")
    if preview and preview["op"] == op:
        res = preview["result"]
        st.success(res.description)
        a, b, c = st.columns(3)
        a.metric("Rows", f"{res.rows_after:,}", f"{res.rows_changed:+,}")
        b.metric("Missing cells", f"{res.missing_after:,}", f"{res.missing_after - res.missing_before:+,}", delta_color="inverse")
        c.metric("Columns", res.df.shape[1], res.df.shape[1] - df.shape[1])
        st.dataframe(pretty(res.df.head(50)), width="stretch")
        apply_col, discard_col = st.columns(2)
        if apply_col.button("✅ Apply this change", width="stretch"):
            session.apply_changes(res.df, res.description)
            state.pop("clean_preview", None)
            state.pop("pdf_bytes", None)
            st.rerun()
        if discard_col.button("Discard preview", width="stretch"):
            state.pop("clean_preview", None)
            st.rerun()

    st.markdown("---")
    u, r = st.columns(2)
    if u.button("↩️ Undo last change", disabled=not session.can_undo, width="stretch"):
        session.undo()
        state.pop("clean_preview", None)
        st.rerun()
    if r.button("♻️ Reset to original upload", disabled=not session.is_modified, width="stretch"):
        session.reset_to_original()
        state.pop("clean_preview", None)
        st.rerun()
    if session.change_log:
        st.subheader("Applied changes")
        for i, entry in enumerate(session.change_log, 1):
            st.markdown(f"{i}. {entry}")


def page_reports() -> None:
    st.title("Download reports")
    if not session.has_data:
        st.info("Upload a dataset first.")
        return
    df, name = session.working_df, (session.dataset_name or "dataset")
    stem = name.rsplit(".", 1)[0]
    st.caption("Downloads use the current (cleaned) data." if session.is_modified else "No cleaning applied yet - downloads match the original upload.")
    c1, c2 = st.columns(2)
    c1.download_button("⬇️ Cleaned data (CSV)", to_csv_bytes(df), f"{stem}_cleaned.csv", "text/csv", width="stretch")
    c2.download_button("⬇️ Cleaned data (Excel)", to_excel_bytes(df), f"{stem}_cleaned.xlsx",
                       "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", width="stretch")
    insights = eda.generate_insights(df)
    st.download_button("⬇️ Key insights (Markdown)", insights_to_markdown(name, insights), f"{stem}_insights.md",
                       "text/markdown", width="stretch")
    st.subheader("PDF analysis summary")
    use_ai = False
    if get_agent().llm_status()[0] == "ready":
        use_ai = st.checkbox("Include a Gemini-written summary (sends the computed insights text to Gemini)")
    if st.button("Generate PDF report", type="primary"):
        with st.spinner("Building PDF..."):
            narrative = get_agent().narrate_insights(insights)[0] if use_ai else None
            try:
                state["pdf_bytes"] = generate_pdf_report(df, name, insights, narrative)
            except Exception as exc:
                logger.exception("PDF generation failed")
                st.error(f"Could not build the PDF ({type(exc).__name__}: {exc}).")
    if state.get("pdf_bytes"):
        st.download_button("⬇️ Download PDF report", state["pdf_bytes"], f"{stem}_report.pdf", "application/pdf", width="stretch")


# ------------------------------------------------------------------ main
selected = render_sidebar()
if session.has_data:
    get_agent()
{"🏠 Overview": page_overview, "🔍 Automated EDA": page_eda, "📈 Visualizations": page_visualizations,
 "💬 AI Chat": page_chat, "🧹 Data Cleaning": page_cleaning, "📄 Reports": page_reports}[selected]()
