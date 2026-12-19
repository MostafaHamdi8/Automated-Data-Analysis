"""Comprehensive test suite covering all 7 required dataset scenarios, error handling, exports, and PDF generation."""

from __future__ import annotations

import io
from datetime import date

import numpy as np
import pandas as pd
import pytest

from modules.data_analysis import (
    analyze_relationship,
    compute_categorical_summary,
    compute_correlation_matrix,
    compute_frequency_distribution,
    compute_groupby_aggregation,
    compute_numerical_summary,
    get_top_correlations,
)
from modules.data_cleaning import (
    compare_dataframes,
    convert_column_type,
    handle_missing_values,
    handle_outliers_iqr,
    remove_duplicates,
)
from modules.data_loader import (
    DatasetLoadError,
    detect_column_types,
    generate_sample_retail_dataset,
    generate_sample_survey_dataset,
    load_dataset_bytes,
)
from modules.data_quality import assess_data_quality, detect_outliers_iqr
from modules.export import (
    build_markdown_analysis_report,
    dataframe_to_csv_bytes,
    dataframe_to_excel_bytes,
    plotly_figure_to_html_bytes,
)
from modules.filtering import apply_filters
from modules.preprocessing import (
    apply_label_encoding,
    apply_missing_imputation,
    apply_onehot_encoding,
    apply_scaling,
)
from modules.report_generator import generate_pdf_report
from modules.visualizations import (
    build_plotly_chart,
    render_static_chart_png,
    validate_chart_config,
)


# ---------------------------------------------------------------------------
# 1 & 2. Developer-survey-style & Completely Different Retail Dataset Tests
# ---------------------------------------------------------------------------

def test_developer_survey_end_to_end():
    df = generate_sample_survey_dataset(seed=7, rows=300)
    orig_snapshot = df.copy(deep=True)
    d_types, issues = detect_column_types(df)

    assert d_types["AnnualCompUSD"] == "numerical"
    assert d_types["Country"] == "categorical"
    assert d_types["SurveyDate"] == "datetime"
    assert d_types["ContributesOSS"] == "boolean"

    quality = assess_data_quality(df, d_types, issues)
    assert 0 <= quality["score"] <= 100
    assert quality["summary"]["rows"] == len(df)
    assert quality["summary"]["missing_cells"] > 0
    assert quality["summary"]["duplicate_rows"] > 0

    # Clean without mutating original
    cleaned, _ = remove_duplicates(df)
    cleaned, _ = handle_missing_values(cleaned, ["AnnualCompUSD", "JobSatisfaction"], "median")
    cleaned, _ = handle_missing_values(cleaned, ["RemoteWork"], "mode")
    cleaned, _ = handle_outliers_iqr(cleaned, ["AnnualCompUSD"], action="cap")

    pd.testing.assert_frame_equal(df, orig_snapshot)
    assert cleaned["AnnualCompUSD"].isna().sum() == 0
    assert cleaned.duplicated().sum() == 0

    # EDA & relationship
    num_sum = compute_numerical_summary(cleaned)
    assert not num_sum.empty and "Mean" in num_sum.columns
    corr = compute_correlation_matrix(cleaned)
    assert not corr.empty
    top = get_top_correlations(corr)
    assert not top.empty
    rel = analyze_relationship(cleaned, "YearsCode", "AnnualCompUSD", "numerical", "numerical")
    assert "Pearson" in rel["summary"]

    # PDF generation
    pdf_bytes = generate_pdf_report(
        cleaned,
        meta={"filename": "survey_2026_synthetic.csv", "format": "CSV"},
        effective_types=d_types,
    )
    assert pdf_bytes.startswith(b"%PDF-")
    assert len(pdf_bytes) > 15_000


def test_retail_dataset_independent_schema():
    df = generate_sample_retail_dataset(seed=11, rows=250)
    d_types, issues = detect_column_types(df)
    assert d_types["Revenue"] == "numerical"
    assert d_types["OrderDate"] == "datetime"
    assert d_types["Returned"] == "boolean"
    assert d_types["Category"] == "categorical"

    # CSV round-trip through loader
    csv_bytes = dataframe_to_csv_bytes(df)
    loaded, meta = load_dataset_bytes(csv_bytes, "retail_test.csv")
    assert loaded.shape == df.shape
    assert meta["format"] == "CSV"

    # Excel round-trip through loader
    xl_bytes = dataframe_to_excel_bytes(df, sheet_name="Sales", extra_sheets={"Stats": compute_numerical_summary(df)})
    loaded_xl, xl_meta = load_dataset_bytes(xl_bytes, "retail_test.xlsx", sheet_name="Sales")
    assert loaded_xl.shape == df.shape
    assert xl_meta["format"] == "Excel"


# ---------------------------------------------------------------------------
# 3. Missing Values Dataset Tests
# ---------------------------------------------------------------------------

def test_missing_value_strategies():
    df = pd.DataFrame(
        {
            "num": [10.0, 20.0, np.nan, 40.0, 50.0],
            "cat": ["A", "A", "B", np.nan, "C"],
            "all_null": [np.nan] * 5,
        }
    )
    # Mean
    res_mean, log_m = handle_missing_values(df, ["num"], "mean")
    assert res_mean["num"].isna().sum() == 0
    assert res_mean.loc[2, "num"] == pytest.approx(30.0)
    assert log_m["missing_after"] == 0

    # Median
    res_med, _ = handle_missing_values(df, ["num"], "median")
    assert res_med.loc[2, "num"] == pytest.approx(30.0)

    # Mode
    res_mode, _ = handle_missing_values(df, ["cat"], "mode")
    assert res_mode.loc[3, "cat"] == "A"

    # Constant
    res_const, _ = handle_missing_values(df, ["cat"], "constant", constant_value="Unknown")
    assert res_const.loc[3, "cat"] == "Unknown"

    # Drop rows
    res_drop_r, _ = handle_missing_values(df, ["num"], "drop_rows")
    assert len(res_drop_r) == 4

    # Drop columns
    res_drop_c, _ = handle_missing_values(df, ["all_null"], "drop_columns")
    assert "all_null" not in res_drop_c.columns

    # Invalid constant for numeric
    with pytest.raises(ValueError):
        handle_missing_values(df, ["num"], "constant", constant_value="not_a_number")


# ---------------------------------------------------------------------------
# 4. Duplicate Records Tests
# ---------------------------------------------------------------------------

def test_duplicate_detection_and_removal():
    df = pd.DataFrame(
        {
            "id": [1, 2, 2, 3, 3, 3],
            "name": ["a", "b", "b", "c", "c", "d"],
        }
    )
    dedup_all, log_all = remove_duplicates(df)
    assert len(dedup_all) == 4
    assert log_all["rows_before"] == 6 and log_all["rows_after"] == 4

    dedup_sub, _ = remove_duplicates(df, subset=["id"], keep="last")
    assert len(dedup_sub) == 3
    assert dedup_sub.loc[dedup_sub["id"] == 3, "name"].iloc[0] == "d"

    comp = compare_dataframes(df, dedup_all)
    assert comp.loc[comp["Metric"] == "Duplicate Rows", "After"].iloc[0] == 0


# ---------------------------------------------------------------------------
# 5. Outlier Detection & Handling Tests
# ---------------------------------------------------------------------------

def test_outlier_iqr_strategies():
    vals = [10, 12, 11, 13, 12, 14, 15, 11, 12, 1000]
    df = pd.DataFrame({"amount": vals})
    info = detect_outliers_iqr(df["amount"])
    assert info["count"] == 1

    # Keep
    kept, _ = handle_outliers_iqr(df, ["amount"], action="keep")
    assert len(kept) == 10 and kept["amount"].max() == 1000

    # Cap
    capped, _ = handle_outliers_iqr(df, ["amount"], action="cap")
    assert len(capped) == 10
    assert capped["amount"].max() == pytest.approx(info["upper_bound"])

    # Remove
    removed, _ = handle_outliers_iqr(df, ["amount"], action="remove")
    assert len(removed) == 9
    assert removed["amount"].max() == 15


# ---------------------------------------------------------------------------
# 6. Datetime Columns & Dynamic Filtering Tests
# ---------------------------------------------------------------------------

def test_datetime_detection_filtering_and_trends():
    df = pd.DataFrame(
        {
            "event_date": pd.date_range("2025-01-01", periods=60, freq="D").astype(str),
            "metric": np.linspace(10, 120, 60),
            "segment": ["Alpha", "Beta"] * 30,
        }
    )
    d_types, issues = detect_column_types(df)
    assert d_types["event_date"] == "datetime"
    assert any(i["column"] == "event_date" for i in issues)

    # Convert string to datetime
    conv_df, _ = convert_column_type(df, "event_date", "datetime")
    assert pd.api.types.is_datetime64_any_dtype(conv_df["event_date"])

    # Dynamic combined filtering
    filters = {
        "event_date": {"type": "datetime", "start": date(2025, 1, 15), "end": date(2025, 1, 31), "include_nulls": False},
        "segment": {"type": "categorical", "values": ["Alpha"], "include_nulls": False},
        "metric": {"type": "numerical", "min": 30.0, "max": 90.0, "include_nulls": False},
    }
    filtered, descs = apply_filters(conv_df, filters, d_types)
    assert len(descs) == 3
    assert not filtered.empty
    assert (filtered["segment"] == "Alpha").all()
    assert filtered["metric"].between(30.0, 90.0).all()

    rel = analyze_relationship(conv_df, "event_date", "metric", "datetime", "numerical")
    assert "Temporal" in rel["method"]


# ---------------------------------------------------------------------------
# 7. Mixed Data Types, Constant Columns & Preprocessing Tests
# ---------------------------------------------------------------------------

def test_mixed_types_and_preprocessing():
    df = pd.DataFrame(
        {
            "price_str": ["$1,200.50", "$850.00", "$430.25", "$999.99", "$1,500.00"],
            "flag_str": ["Yes", "No", "Yes", "Yes", "No"],
            "category": ["X", "Y", "X", "Z", "Y"],
            "const_col": ["SAME"] * 5,
            "score": [10.0, 20.0, np.nan, 40.0, 50.0],
        }
    )
    d_types, issues = detect_column_types(df)
    assert d_types["price_str"] == "numerical"
    assert d_types["flag_str"] == "boolean"
    assert d_types["category"] == "categorical"
    assert len(issues) >= 2

    quality = assess_data_quality(df, d_types, issues)
    assert "const_col" in quality["constant_columns"]

    # Convert price_str safely
    conv_df, _ = convert_column_type(df, "price_str", "float")
    assert pd.api.types.is_float_dtype(conv_df["price_str"])
    assert conv_df.loc[0, "price_str"] == pytest.approx(1200.50)

    # Preprocessing pipeline
    imp_df, _ = apply_missing_imputation(conv_df, ["score"], strategy="mean")
    assert imp_df["score"].isna().sum() == 0

    le_df, _ = apply_label_encoding(imp_df, ["category"])
    assert pd.api.types.is_numeric_dtype(le_df["category"])

    oh_df, _ = apply_onehot_encoding(imp_df, ["category"], drop_first=False)
    assert "category_X" in oh_df.columns and "category_Y" in oh_df.columns

    std_df, _ = apply_scaling(imp_df, ["score", "price_str"], scaler_type="standard")
    assert std_df["score"].mean() == pytest.approx(0.0, abs=1e-5)

    mm_df, _ = apply_scaling(imp_df, ["score"], scaler_type="minmax")
    assert mm_df["score"].min() == pytest.approx(0.0)
    assert mm_df["score"].max() == pytest.approx(1.0)

    # Scaling a categorical column must fail cleanly
    with pytest.raises(ValueError):
        apply_scaling(imp_df, ["category"], scaler_type="standard")


# ---------------------------------------------------------------------------
# Visualization & Validation Tests (all 7 chart types + HTML/PNG)
# ---------------------------------------------------------------------------

def test_all_seven_charts_and_validation():
    df = generate_sample_retail_dataset(seed=3, rows=120)
    d_types, _ = detect_column_types(df)

    # Invalid combos must be blocked
    ok, _ = validate_chart_config("Scatter Plot", d_types, x_col="Category", y_col="Revenue")
    assert not ok
    ok, _ = validate_chart_config("Histogram", d_types, x_col="Region")
    assert not ok
    ok, _ = validate_chart_config("Pie Chart", d_types, x_col="Revenue")
    assert not ok

    specs = [
        {"chart_type": "Histogram", "x_col": "Revenue"},
        {"chart_type": "Bar Chart", "x_col": "Category", "y_col": "Revenue", "agg_func": "sum"},
        {"chart_type": "Pie Chart", "x_col": "Region"},
        {"chart_type": "Box Plot", "x_col": "Category", "y_col": "Profit"},
        {"chart_type": "Scatter Plot", "x_col": "UnitPrice", "y_col": "Revenue", "show_trendline": True},
        {"chart_type": "Line Chart", "x_col": "OrderDate", "y_col": "Revenue", "agg_func": "mean"},
        {"chart_type": "Correlation Heatmap", "corr_cols": ["Quantity", "UnitPrice", "Revenue", "Profit"]},
    ]
    for spec in specs:
        fig = build_plotly_chart(df, effective_types=d_types, **spec)
        html_bytes = plotly_figure_to_html_bytes(fig)
        assert b"plotly" in html_bytes.lower()
        png_spec = {k: v for k, v in spec.items() if k != "show_trendline"}
        png_bytes = render_static_chart_png(df, effective_types=d_types, dpi=100, **png_spec)
        assert png_bytes.startswith(b"\x89PNG")


# ---------------------------------------------------------------------------
# Error Handling & Edge Cases
# ---------------------------------------------------------------------------

def test_loader_error_handling():
    with pytest.raises(DatasetLoadError):
        load_dataset_bytes(b"hello", "notes.txt")
    with pytest.raises(DatasetLoadError):
        load_dataset_bytes(b"", "empty.csv")
    with pytest.raises(DatasetLoadError):
        load_dataset_bytes(b"col1,col2,col3\n", "headers_only.csv")
    with pytest.raises(DatasetLoadError):
        load_dataset_bytes(b"not a real excel zip", "broken.xlsx")


def test_eda_groupby_and_markdown_export():
    df = generate_sample_retail_dataset(seed=5, rows=100)
    d_types, issues = detect_column_types(df)
    grp = compute_groupby_aggregation(df, ["Region"], "Revenue", ["count", "mean", "sum"])
    assert {"Region", "count", "mean", "sum"}.issubset(grp.columns)

    freq = compute_frequency_distribution(df, "Category", top_n=5)
    assert not freq.empty

    cat_sum = compute_categorical_summary(df)
    assert not cat_sum.empty

    quality = assess_data_quality(df, d_types, issues)
    md = build_markdown_analysis_report(
        {"filename": "test.csv"},
        quality,
        compute_numerical_summary(df),
        cat_sum,
        [],
        [],
    )
    assert b"Automated Data Analysis Report" in md
