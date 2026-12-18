import pytest

from data_processing.data_loader import DataLoadError, load_dataframe
from utils.validators import ValidationError


def test_load_csv(csv_bytes):
    df = load_dataframe(csv_bytes, "sales.csv")
    assert df.shape == (6, 5)
    assert str(df["date"].dtype).startswith("datetime64")  # dates auto-detected
    assert df["revenue"].isna().sum() == 1


def test_load_excel(xlsx_bytes):
    df = load_dataframe(xlsx_bytes, "sales.xlsx")
    assert df.shape == (6, 5)
    assert list(df.columns) == ["date", "product", "region", "revenue", "quantity"]


def test_semicolon_csv_and_numeric_text():
    raw = b"name;amount\nA;1,000\nB;2,500\nC;3,000\n"
    df = load_dataframe(raw, "x.csv")
    assert list(df.columns) == ["name", "amount"]
    assert df["amount"].sum() == 6500  # "1,000" converted to a number


def test_duplicate_and_blank_column_names():
    df = load_dataframe(b"a,a, \n1,2,3\n4,5,6\n", "x.csv")
    assert len(set(df.columns)) == 3


def test_fully_empty_rows_are_dropped():
    df = load_dataframe(b"a,b\n1,2\n,\n3,4\n", "x.csv")
    assert len(df) == 2


def test_rejects_unsupported_extension():
    with pytest.raises(ValidationError, match="Unsupported"):
        load_dataframe(b"hello", "notes.txt")


def test_rejects_empty_file():
    with pytest.raises(ValidationError, match="empty"):
        load_dataframe(b"", "x.csv")


def test_rejects_header_only_csv():
    with pytest.raises((DataLoadError, ValidationError)):
        load_dataframe(b"a,b,c\n", "x.csv")


def test_rejects_corrupt_excel():
    with pytest.raises(DataLoadError):
        load_dataframe(b"this is not an excel file", "broken.xlsx")


def test_rejects_oversized_file(monkeypatch):
    monkeypatch.setenv("MAX_UPLOAD_MB", "1")
    with pytest.raises(ValidationError, match="too large"):
        load_dataframe(b"a,b\n" + b"1,2\n" * 400_000, "big.csv")


def test_latin1_encoded_csv():
    df = load_dataframe("city,amount\nZ\u00fcrich,5\nPune,7\n".encode("latin-1"), "x.csv")
    assert "Z\u00fcrich" in df["city"].tolist()
