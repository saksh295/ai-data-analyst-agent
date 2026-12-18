import numpy as np
import pytest

from data_processing import eda
from tools.base import ToolError
from tools.correlation_tools import correlation_analysis
from tools.dataset_tools import calculate, dataset_summary, filter_and_sort, missing_value_analysis
from tools.outlier_tools import detect_outliers, outlier_mask
from tools.statistics_tools import descriptive_statistics, group_by_analysis, time_series_analysis
from utils.validators import ValidationError


def test_missing_value_detection(small_df):
    table = eda.missing_summary(small_df)
    assert dict(zip(table["column"], table["missing"])) == {"region": 1, "revenue": 1}
    assert "region" in missing_value_analysis(small_df).summary or "revenue" in missing_value_analysis(small_df).summary


def test_no_missing_values_message(small_df):
    assert "no missing" in missing_value_analysis(small_df.dropna()).summary.lower()


def test_duplicate_detection(dup_df, small_df):
    assert eda.duplicate_info(dup_df)["count"] == 1
    assert eda.duplicate_info(small_df)["count"] == 0
    assert dataset_summary(dup_df).data["duplicate_rows"] == 1


def test_descriptive_statistics_match_numpy(small_df):
    row = descriptive_statistics(small_df, ["revenue"]).table.iloc[0]
    values = small_df["revenue"].dropna().to_numpy()
    assert row["mean"] == pytest.approx(values.mean(), abs=1e-3)
    assert row["median"] == pytest.approx(np.median(values), abs=1e-3)
    assert row["std"] == pytest.approx(values.std(ddof=1), abs=1e-3)
    assert row["min"] == 100 and row["max"] == 300


def test_group_by_analysis(small_df):
    res = group_by_analysis(small_df, "product", "revenue", "sum")
    assert list(res.table["product"]) == ["B", "C", "A"]
    assert res.table.iloc[0, -1] == 450
    assert "B" in res.summary


def test_group_by_ascending_and_top_n(small_df):
    res = group_by_analysis(small_df, "product", "revenue", "sum", top_n=1, ascending=True)
    assert len(res.table) == 1 and res.table.iloc[0]["product"] == "A"


def test_group_by_count_and_loose_column_names(small_df):
    res = group_by_analysis(small_df, "PRODUCT", agg="count")
    assert res.table.set_index("product")["count"].to_dict() == {"A": 3, "B": 2, "C": 1}


def test_group_by_rejects_text_aggregation(small_df):
    with pytest.raises(ToolError):
        group_by_analysis(small_df, "product", "region", "sum")


def test_group_by_unknown_column(small_df):
    with pytest.raises(ValidationError, match="not found"):
        group_by_analysis(small_df, "colour", "revenue")


def test_time_series_monthly_and_yearly(small_df):
    monthly = time_series_analysis(small_df, "date", "revenue", "sum", "month")
    assert monthly.table["value"].tolist()[:3] == [300.0, 150.0, 300.0]
    yearly = time_series_analysis(small_df, "date", "revenue", "sum", "year")
    assert yearly.table["value"].tolist() == [750.0, 250.0]
    assert yearly.table["pct_change"].iloc[1] == pytest.approx(-66.67, abs=0.01)


def test_time_series_without_date_column(small_df):
    with pytest.raises(ToolError, match="date"):
        time_series_analysis(small_df.drop(columns="date"))


def test_calculate_with_filter(small_df):
    assert calculate(small_df, "revenue", "sum").data["value"] == 1000
    res = calculate(small_df, "revenue", "sum", [{"column": "region", "op": "eq", "value": "north"}])
    assert res.data["value"] == 500  # case-insensitive match
    assert calculate(small_df, None, "count").data["value"] == 6


def test_calculate_invalid_inputs(small_df):
    with pytest.raises(ToolError):
        calculate(small_df, "product", "sum")
    with pytest.raises(ToolError):
        calculate(small_df, "revenue", "sum", [{"column": "region", "op": "eq", "value": "Nowhere"}])
    with pytest.raises(ValidationError):
        calculate(small_df, "revenue", "banana")


def test_filter_and_sort(small_df):
    res = filter_and_sort(small_df, [{"column": "revenue", "op": "gt", "value": 150}], "revenue", False, 2)
    assert res.table["revenue"].tolist() == [300.0, 250.0]
    with pytest.raises(ValidationError):
        filter_and_sort(small_df, [{"column": "revenue", "op": "drop table", "value": 1}])
    with pytest.raises(ValidationError):
        filter_and_sort(small_df, limit=-5)


def test_correlation_analysis(sales_df):
    res = correlation_analysis(sales_df, ["quantity", "revenue", "profit"])
    assert res.figure is not None
    assert "not prove" in res.summary or "No pair" in res.summary
    with pytest.raises(ToolError):
        correlation_analysis(sales_df[["revenue"]])


def test_outlier_detection_flags_extreme_value(small_df):
    df = small_df.copy()
    df["quantity"] = [10, 11, 12, 10, 11, 500]
    assert outlier_mask(df["quantity"], "iqr").tolist() == [False] * 5 + [True]
    assert detect_outliers(df, "quantity", "iqr").data["count"] == 1
    assert detect_outliers(df, "quantity", "isolation_forest").table is not None
    with pytest.raises(ValidationError):
        detect_outliers(df, "quantity", "magic")


def test_insights_are_grounded(sales_df):
    text = " ".join(eda.generate_insights(sales_df))
    top_product = sales_df.groupby("product")["revenue"].sum().idxmax()
    assert top_product in text
    assert "cause" not in text.lower().replace("not that one causes", "")
