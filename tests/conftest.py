"""Shared fixtures. Tests never need a Gemini key or internet access."""
import io
import os

os.environ["GEMINI_API_KEY"] = ""  # force offline mode even if a real .env exists

import pandas as pd  # noqa: E402
import pytest  # noqa: E402

from data_processing.sample_data import make_sales_sample  # noqa: E402


@pytest.fixture
def small_df() -> pd.DataFrame:
    """Tiny dataset with hand-checkable answers."""
    return pd.DataFrame({
        "date": pd.to_datetime(["2023-01-05", "2023-01-20", "2023-02-10", "2023-03-15", "2024-01-10", "2024-02-11"]),
        "product": ["A", "B", "A", "C", "A", "B"],
        "region": ["North", "South", "North", None, "South", "North"],
        "revenue": [100.0, 200.0, 150.0, 300.0, None, 250.0],
        "quantity": [1, 2, 3, 4, 5, 6],
    })


@pytest.fixture
def dup_df(small_df) -> pd.DataFrame:
    return pd.concat([small_df, small_df.iloc[[0]]], ignore_index=True)


@pytest.fixture
def sales_df() -> pd.DataFrame:
    return make_sales_sample(rows=300, seed=7)


@pytest.fixture
def csv_bytes(small_df) -> bytes:
    return small_df.to_csv(index=False).encode("utf-8")


@pytest.fixture
def xlsx_bytes(small_df) -> bytes:
    buffer = io.BytesIO()
    small_df.to_excel(buffer, index=False)
    return buffer.getvalue()
