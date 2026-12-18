"""Downloadable outputs: CSV, Excel and a PDF analysis summary."""
from __future__ import annotations

import io
from datetime import datetime

import pandas as pd
from fpdf import FPDF

from data_processing import eda
from data_processing.preprocessing import numeric_columns
from visualization.charts import static_correlation_heatmap_png


def to_csv_bytes(df: pd.DataFrame) -> bytes:
    """UTF-8 with BOM so Excel on Windows opens accents correctly."""
    return df.to_csv(index=False).encode("utf-8-sig")


def to_excel_bytes(df: pd.DataFrame, sheet_name: str = "Cleaned data") -> bytes:
    export = df.copy()
    for col in export.columns:  # Excel cannot store timezone-aware datetimes
        if isinstance(export[col].dtype, pd.DatetimeTZDtype):
            export[col] = export[col].dt.tz_localize(None)
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        export.to_excel(writer, index=False, sheet_name=sheet_name[:31])
    return buffer.getvalue()


def insights_to_markdown(dataset_name: str, insights: list[str]) -> str:
    lines = [f"# Key insights - {dataset_name}", f"_Generated {datetime.now():%Y-%m-%d %H:%M}_", ""]
    lines += [f"- {i}" for i in insights]
    return "\n".join(lines) + "\n"


def _latin(text: object) -> str:
    """The built-in PDF fonts only support Latin-1; replace anything else safely."""
    replacements = {"\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"', "\u2013": "-", "\u2014": "-", "\u20b9": "Rs "}
    out = str(text)
    for src, dst in replacements.items():
        out = out.replace(src, dst)
    return out.encode("latin-1", "replace").decode("latin-1")


class _Report(FPDF):
    def footer(self) -> None:
        self.set_y(-12)
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(120)
        self.cell(0, 8, f"AI Data Analyst Agent - page {self.page_no()}", align="C")


def _heading(pdf: FPDF, text: str) -> None:
    pdf.ln(3)
    pdf.set_font("Helvetica", "B", 13)
    pdf.set_text_color(79, 70, 229)
    pdf.cell(0, 8, _latin(text), new_x="LMARGIN", new_y="NEXT")
    pdf.set_text_color(30)
    pdf.set_font("Helvetica", "", 10)


def _paragraph(pdf: FPDF, text: str) -> None:
    pdf.set_x(pdf.l_margin)
    pdf.multi_cell(0, 5.5, _latin(text), new_x="LMARGIN", new_y="NEXT")


def _table(pdf: FPDF, df: pd.DataFrame, max_rows: int = 15, max_cols: int = 8) -> None:
    if df is None or df.empty:
        _paragraph(pdf, "No data.")
        return
    data = df.iloc[:max_rows, :max_cols]
    width = (pdf.w - pdf.l_margin - pdf.r_margin) / len(data.columns)
    chars = max(int(width / 1.9), 4)
    pdf.set_font("Helvetica", "B", 8)
    pdf.set_fill_color(238, 240, 255)
    for col in data.columns:
        pdf.cell(width, 6, _latin(str(col))[:chars], border=1, fill=True)
    pdf.ln()
    pdf.set_font("Helvetica", "", 8)
    for row in data.itertuples(index=False):
        for value in row:
            text = f"{value:,.2f}" if isinstance(value, float) else str(value)
            pdf.cell(width, 6, _latin(text)[:chars], border=1)
        pdf.ln()
    pdf.set_font("Helvetica", "", 10)


def generate_pdf_report(df: pd.DataFrame, dataset_name: str, insights: list[str] | None = None,
                        narrative: str | None = None) -> bytes:
    """Build the PDF summary: overview, insights, statistics, missing values, correlations."""
    report = eda.run_eda(df)
    insights = insights if insights is not None else eda.generate_insights(df)
    ov = report["overview"]

    pdf = _Report(format="A4")
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 20)
    pdf.cell(0, 12, "Data Analysis Report", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 10)
    pdf.set_text_color(100)
    pdf.cell(0, 6, _latin(f"Dataset: {dataset_name}   |   Generated: {datetime.now():%Y-%m-%d %H:%M}"),
             new_x="LMARGIN", new_y="NEXT")
    pdf.set_text_color(30)

    _heading(pdf, "1. Dataset overview")
    _paragraph(pdf, f"Rows: {ov['rows']:,}   Columns: {ov['columns']}   Memory: {ov['memory_mb']} MB\n"
                    f"Numeric: {ov['numeric_columns']}   Categorical: {ov['categorical_columns']}   Date/time: {ov['datetime_columns']}\n"
                    f"Missing cells: {ov['missing_cells']:,} ({ov['missing_pct']}%)   Duplicate rows: {ov['duplicate_rows']:,}")

    _heading(pdf, "2. Key insights (computed from the data)")
    for item in insights:
        _paragraph(pdf, f"- {item}")
    if narrative:
        _heading(pdf, "AI-written summary of the findings above")
        _paragraph(pdf, narrative)

    _heading(pdf, "3. Descriptive statistics")
    stats = report["descriptive"]
    _table(pdf, stats[["column", "count", "mean", "median", "std", "min", "max"]] if not stats.empty else stats)

    _heading(pdf, "4. Missing values")
    _table(pdf, report["missing"]) if not report["missing"].empty else _paragraph(pdf, "No missing values.")

    _heading(pdf, "5. Outlier overview (IQR rule)")
    _table(pdf, report["outliers"])

    corr = report["correlation"]
    if corr is not None and len(corr) >= 2 and len(numeric_columns(df)) <= 25:
        pdf.add_page()
        _heading(pdf, "6. Correlations")
        _paragraph(pdf, "Correlation shows that columns move together; it does not show that one causes the other.")
        pdf.image(io.BytesIO(static_correlation_heatmap_png(corr)), x=pdf.l_margin, w=pdf.w - pdf.l_margin - pdf.r_margin)
    return bytes(pdf.output())
