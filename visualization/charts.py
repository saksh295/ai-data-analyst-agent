"""Chart builders. Plotly for interactive charts, Matplotlib/Seaborn for static (PDF) images."""
from __future__ import annotations

import io

import matplotlib

matplotlib.use("Agg")  # headless backend (works on Windows without a display)
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import plotly.express as px  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import seaborn as sns  # noqa: E402

PALETTE = ["#4F46E5", "#06B6D4", "#F59E0B", "#10B981", "#EF4444", "#8B5CF6", "#EC4899", "#64748B"]


def _style(fig: go.Figure, title: str | None) -> go.Figure:
    fig.update_layout(
        title=dict(text=title or "", x=0.01, font=dict(size=18)),
        template="plotly_white",
        colorway=PALETTE,
        margin=dict(l=40, r=20, t=60, b=40),
        font=dict(family="Inter, Segoe UI, sans-serif", size=13),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
    )
    return fig


def bar_chart(df: pd.DataFrame, x: str, y: str, title: str | None = None, horizontal: bool = False) -> go.Figure:
    fig = px.bar(df, x=y if horizontal else x, y=x if horizontal else y,
                 orientation="h" if horizontal else "v", text_auto=".3s")
    if horizontal:
        fig.update_yaxes(autorange="reversed")
    return _style(fig, title)


def line_chart(df: pd.DataFrame, x: str, y: str, title: str | None = None) -> go.Figure:
    fig = px.line(df, x=x, y=y, markers=True)
    return _style(fig, title)


def pie_chart(df: pd.DataFrame, names: str, values: str, title: str | None = None) -> go.Figure:
    fig = px.pie(df, names=names, values=values, hole=0.35)
    fig.update_traces(textposition="inside", textinfo="percent+label")
    return _style(fig, title)


def histogram(df: pd.DataFrame, column: str, bins: int = 30, title: str | None = None) -> go.Figure:
    fig = px.histogram(df, x=column, nbins=bins, marginal="box")
    return _style(fig, title)


def scatter_plot(df: pd.DataFrame, x: str, y: str, color: str | None = None, title: str | None = None) -> go.Figure:
    fig = px.scatter(df, x=x, y=y, color=color, opacity=0.7)
    return _style(fig, title)


def box_plot(df: pd.DataFrame, y: str, x: str | None = None, title: str | None = None) -> go.Figure:
    fig = px.box(df, y=y, x=x, color=x, points="outliers")
    return _style(fig, title)


def correlation_heatmap(corr: pd.DataFrame, title: str | None = "Correlation heatmap") -> go.Figure:
    fig = px.imshow(corr, text_auto=".2f", zmin=-1, zmax=1, color_continuous_scale="RdBu_r", aspect="auto")
    return _style(fig, title)


def static_correlation_heatmap_png(corr: pd.DataFrame) -> bytes:
    """Seaborn heatmap rendered to PNG bytes (used inside the PDF report)."""
    size = max(4.0, min(10.0, 0.9 * len(corr)))
    fig, ax = plt.subplots(figsize=(size, size * 0.8))
    try:
        sns.heatmap(corr, annot=len(corr) <= 10, fmt=".2f", cmap="RdBu_r", vmin=-1, vmax=1, ax=ax)
        ax.set_title("Correlation heatmap")
        buffer = io.BytesIO()
        fig.tight_layout()
        fig.savefig(buffer, format="png", dpi=130)
        return buffer.getvalue()
    finally:
        plt.close(fig)
