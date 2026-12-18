import pandas as pd
import pytest

from tools.base import ToolError
from tools.cleaning_tools import apply_cleaning
from utils.session_manager import SessionManager
from utils.validators import ValidationError


def test_drop_missing_rows(small_df):
    res = apply_cleaning(small_df, "drop_missing_rows")
    assert res.rows_after == 4 and res.missing_after == 0


def test_fill_missing_numeric_and_text(small_df):
    res = apply_cleaning(small_df, "fill_missing", column="revenue", strategy="mean")
    assert res.df["revenue"].isna().sum() == 0
    assert res.df["revenue"].iloc[4] == pytest.approx(200.0)
    res = apply_cleaning(small_df, "fill_missing", column=None, strategy="median")  # text column falls back to mode
    assert res.missing_after == 0


def test_fill_missing_constant_validation(small_df):
    with pytest.raises(ToolError):
        apply_cleaning(small_df, "fill_missing", column="revenue", strategy="constant")
    with pytest.raises(ToolError):
        apply_cleaning(small_df, "fill_missing", column="revenue", strategy="constant", value="abc")
    with pytest.raises(ToolError):
        apply_cleaning(small_df, "fill_missing", column="region", strategy="mean")


def test_remove_duplicates(dup_df):
    res = apply_cleaning(dup_df, "drop_duplicates")
    assert res.rows_before == 7 and res.rows_after == 6


def test_convert_type_reports_failures():
    df = pd.DataFrame({"x": ["1", "2", "oops"]})
    res = apply_cleaning(df, "convert_type", column="x", target="numeric")
    assert res.df["x"].isna().sum() == 1 and "could not be converted" in res.description


def test_rename_column(small_df):
    res = apply_cleaning(small_df, "rename_column", column="revenue", new_name="sales")
    assert "sales" in res.df.columns and "revenue" not in res.df.columns
    with pytest.raises(ValidationError):
        apply_cleaning(small_df, "rename_column", column="revenue", new_name="product")


def test_filter_rows(small_df):
    res = apply_cleaning(small_df, "filter_rows", filters=[{"column": "product", "op": "eq", "value": "A"}])
    assert res.rows_after == 3
    with pytest.raises(ToolError):
        apply_cleaning(small_df, "filter_rows", filters=[{"column": "product", "op": "eq", "value": "Z"}])


def test_handle_outliers_remove_and_cap():
    df = pd.DataFrame({"v": [10, 11, 12, 10, 11, 500]})
    assert apply_cleaning(df, "handle_outliers", column="v", action="remove").rows_after == 5
    capped = apply_cleaning(df, "handle_outliers", column="v", action="cap").df
    assert capped["v"].max() < 500 and len(capped) == 6


def test_unknown_operation_and_bad_params(small_df):
    with pytest.raises(ValidationError):
        apply_cleaning(small_df, "format_hard_drive")
    with pytest.raises(ValidationError):
        apply_cleaning(small_df, "drop_duplicates", nonsense=1)


def test_cleaning_never_mutates_input(small_df):
    snapshot = small_df.copy()
    apply_cleaning(small_df, "drop_missing_rows")
    apply_cleaning(small_df, "fill_missing", column="revenue", strategy="mean")
    pd.testing.assert_frame_equal(small_df, snapshot)


def test_session_preserves_original_and_supports_undo(small_df):
    session = SessionManager({})
    session.load_dataset(small_df, "demo.csv")
    session.apply_changes(apply_cleaning(session.working_df, "drop_missing_rows").df, "dropped")
    session.apply_changes(apply_cleaning(session.working_df, "rename_column", column="revenue", new_name="sales").df, "renamed")
    assert len(session.working_df) == 4 and len(session.original_df) == 6
    assert session.undo() and "revenue" in session.working_df.columns
    assert session.change_log == ["dropped"]
    session.reset_to_original()
    assert len(session.working_df) == 6 and not session.is_modified and not session.can_undo
    assert session.undo() is False
