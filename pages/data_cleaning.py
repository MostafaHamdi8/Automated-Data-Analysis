"""Data Cleaning page: missing values, duplicates, type conversion, IQR outliers, before/after comparison."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from modules.data_cleaning import (
    compare_dataframes,
    convert_column_type,
    get_missing_summary,
    handle_missing_values,
    handle_outliers_iqr,
    remove_duplicates,
)
from modules.data_loader import detect_column_types
from modules.data_quality import detect_outliers_iqr
from modules.utils import (
    get_active_df,
    get_effective_types,
    group_columns_by_type,
    has_dataset,
    render_empty_state,
    render_page_header,
    reset_to_original,
    sanitize_arrow_df,
)


def _commit_cleaned(new_df: pd.DataFrame, log_entry: dict) -> None:
    """Safely update working_df and cleaned_df while keeping original_df untouched."""
    st.session_state["working_df"] = new_df.copy(deep=True)
    st.session_state["cleaned_df"] = new_df.copy(deep=True)
    detected_types, type_issues = detect_column_types(new_df)
    st.session_state["detected_types"] = detected_types
    st.session_state["type_issues"] = type_issues
    st.session_state["cleaning_log"] = list(st.session_state.get("cleaning_log", [])) + [log_entry]
    st.session_state["analysis_cache"] = {}
    st.session_state["active_filters"] = {}
    st.session_state["data_version"] = int(st.session_state.get("data_version", 0)) + 1


def render() -> None:
    """Render the configurable Data Cleaning studio."""
    render_page_header(
        "Data Cleaning",
        "Inspect and resolve missing values, duplicates, data types, and IQR outliers — your original dataset is always preserved.",
    )

    if not has_dataset():
        render_empty_state(
            "No Dataset Loaded",
            "Upload a CSV or Excel file from the sidebar to start cleaning your data.",
        )
        return

    df = get_active_df()
    orig_df = st.session_state["original_df"]
    assert df is not None and orig_df is not None

    eff_types = get_effective_types(
        df,
        st.session_state.get("detected_types"),
        st.session_state.get("type_overrides"),
    )
    grouped = group_columns_by_type(eff_types)

    # Top Before-vs-After comparison strip (Original vs Current Working)
    with st.expander("Original vs. Current Working Copy Comparison", expanded=bool(st.session_state.get("cleaning_log"))):
        comp_df = compare_dataframes(orig_df, df)
        st.dataframe(comp_df, width="stretch", hide_index=True)
        if st.session_state.get("cleaning_log"):
            if st.button("Reset All Changes & Restore Original Dataset", type="secondary"):
                reset_to_original()
                st.success("Restored the untouched original dataset.")
                st.rerun()

    tab_miss, tab_dup, tab_types, tab_out, tab_log = st.tabs(
        ["Missing Values", "Duplicates", "Type Conversion", "Outliers (IQR)", "Cleaning Log"]
    )

    # ---- TAB 1: Missing Values ----
    with tab_miss:
        miss_summary = get_missing_summary(df)
        cols_with_missing = miss_summary[miss_summary["Missing Count"] > 0]["Column"].tolist()

        if not cols_with_missing:
            st.success("Great news — your active dataset has zero missing values!")
        else:
            st.markdown(f"**{len(cols_with_missing)}** column(s) currently contain missing values.")
            st.dataframe(miss_summary[miss_summary["Missing Count"] > 0], width="stretch", hide_index=True)

            st.markdown("#### Configure Missing Value Operation")
            mc1, mc2 = st.columns([2, 1.5])
            with mc1:
                sel_cols = st.multiselect(
                    "Select target column(s)",
                    options=cols_with_missing,
                    default=cols_with_missing[:1],
                    key=f"clean_miss_cols_{st.session_state.get('data_version', 0)}",
                )
            with mc2:
                strategy_label = st.selectbox(
                    "Cleaning strategy",
                    [
                        "Mean Imputation (numeric)",
                        "Median Imputation (numeric)",
                        "Mode Imputation (most frequent)",
                        "Constant Value Replacement",
                        "Drop Rows with Missing",
                        "Drop Selected Columns",
                    ],
                    key="clean_miss_strategy",
                )
            strategy_map = {
                "Mean Imputation (numeric)": "mean",
                "Median Imputation (numeric)": "median",
                "Mode Imputation (most frequent)": "mode",
                "Constant Value Replacement": "constant",
                "Drop Rows with Missing": "drop_rows",
                "Drop Selected Columns": "drop_columns",
            }
            strat = strategy_map[strategy_label]
            const_val = None
            if strat == "constant":
                const_val = st.text_input("Replacement constant value", placeholder="e.g., 0 or Unknown", key="clean_miss_const")

            if st.button("Apply Missing Value Operation", type="primary", key="btn_apply_missing"):
                try:
                    new_df, log_entry = handle_missing_values(df, sel_cols, strat, constant_value=const_val)
                    _commit_cleaned(new_df, log_entry)
                    st.success(log_entry["details"])
                    st.rerun()
                except Exception as exc:
                    st.error(f"Could not apply cleaning operation: {exc}")

    # ---- TAB 2: Duplicate Rows ----
    with tab_dup:
        total_dups = int(df.duplicated().sum())
        dc1, dc2 = st.columns(2)
        dc1.metric("Exact Duplicate Rows", f"{total_dups:,}")
        dc2.metric("Duplicate %", f"{total_dups / max(len(df), 1) * 100:.2f}%")

        subset_cols = st.multiselect(
            "Check duplicates based on subset of columns (leave empty for full rows)",
            options=list(df.columns),
            key="clean_dup_subset",
        )
        keep_opt = st.selectbox("Which duplicate record to keep?", ["first", "last"], key="clean_dup_keep")
        subset_dups = int(df.duplicated(subset=subset_cols or None, keep=keep_opt).sum())
        st.caption(f"Duplicate rows detected with current selection: **{subset_dups:,}**")

        if subset_dups > 0:
            with st.expander("Preview Duplicate Rows"):
                dup_preview = df[df.duplicated(subset=subset_cols or None, keep=False)]
                st.dataframe(sanitize_arrow_df(dup_preview.head(30)), width="stretch")

        if st.button("Remove Duplicate Rows", type="primary", disabled=(subset_dups == 0), key="btn_remove_dups"):
            try:
                new_df, log_entry = remove_duplicates(df, subset=subset_cols or None, keep=keep_opt)
                _commit_cleaned(new_df, log_entry)
                st.success(log_entry["details"])
                st.rerun()
            except Exception as exc:
                st.error(f"Duplicate removal failed: {exc}")

    # ---- TAB 3: Type Conversion ----
    with tab_types:
        st.markdown("#### Convert Column Data Types")
        schema_preview = pd.DataFrame(
            [{"Column": c, "Pandas Dtype": str(df[c].dtype), "Detected Type": eff_types.get(c, "").title()} for c in df.columns]
        )
        st.dataframe(schema_preview, width="stretch", hide_index=True)

        tc1, tc2 = st.columns(2)
        with tc1:
            t_col = st.selectbox("Column to convert", list(df.columns), key="clean_type_col")
        with tc2:
            target_t = st.selectbox(
                "Target data type",
                ["numeric", "integer", "float", "datetime", "boolean", "categorical", "string"],
                key="clean_type_target",
            )
        if st.button("Convert Column Type", type="primary", key="btn_convert_type"):
            try:
                new_df, log_entry = convert_column_type(df, t_col, target_t)
                _commit_cleaned(new_df, log_entry)
                st.success(log_entry["details"])
                st.rerun()
            except Exception as exc:
                st.error(f"Type conversion failed: {exc}")

    # ---- TAB 4: Outliers (IQR) ----
    with tab_out:
        num_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c])]
        if not num_cols:
            st.info("No numerical columns available for IQR outlier detection.")
        else:
            factor = st.slider("IQR multiplier (standard is 1.5; extreme is 3.0)", 1.0, 3.5, 1.5, 0.25, key="clean_iqr_factor")
            out_rows = []
            for col in num_cols:
                info = detect_outliers_iqr(df[col], factor=factor)
                out_rows.append(
                    {
                        "Column": col,
                        "Outlier Count": info["count"],
                        "Outlier %": info["percentage"],
                        "Lower Bound": info["lower_bound"],
                        "Upper Bound": info["upper_bound"],
                        "Min": info["min"],
                        "Max": info["max"],
                    }
                )
            out_df = pd.DataFrame(out_rows).sort_values("Outlier Count", ascending=False)
            st.dataframe(out_df, width="stretch", hide_index=True)

            cols_with_outliers = out_df[out_df["Outlier Count"] > 0]["Column"].tolist()
            oc1, oc2 = st.columns(2)
            with oc1:
                sel_out_cols = st.multiselect(
                    "Select numerical columns",
                    options=num_cols,
                    default=cols_with_outliers[:2] if cols_with_outliers else num_cols[:1],
                    key=f"clean_out_cols_{st.session_state.get('data_version', 0)}",
                )
            with oc2:
                out_action = st.selectbox(
                    "Outlier handling strategy",
                    ["cap", "remove", "keep"],
                    format_func=lambda x: {
                        "cap": "Cap / Winsorize to IQR Bounds",
                        "remove": "Remove Outlier Rows",
                        "keep": "Keep Outliers (Log Detection Only)",
                    }[x],
                    key="clean_out_action",
                )

            if st.button("Apply Outlier Strategy", type="primary", key="btn_apply_outliers"):
                try:
                    new_df, log_entry = handle_outliers_iqr(df, sel_out_cols, action=out_action, factor=factor)
                    if out_action != "keep":
                        _commit_cleaned(new_df, log_entry)
                    else:
                        st.session_state["cleaning_log"] = list(st.session_state.get("cleaning_log", [])) + [log_entry]
                    st.success(log_entry["details"])
                    st.rerun()
                except Exception as exc:
                    st.error(f"Outlier operation failed: {exc}")

    # ---- TAB 5: Audit Log ----
    with tab_log:
        log = st.session_state.get("cleaning_log", [])
        if not log:
            st.info("No cleaning operations have been applied yet.")
        else:
            log_df = pd.DataFrame(
                [
                    {
                        "Timestamp": e.get("timestamp", ""),
                        "Operation": e.get("operation", ""),
                        "Columns": ", ".join(str(c) for c in e.get("columns", [])[:5]),
                        "Rows": f"{e.get('rows_before', '')} → {e.get('rows_after', '')}",
                        "Cols": f"{e.get('cols_before', '')} → {e.get('cols_after', '')}",
                        "Details": e.get("details", ""),
                    }
                    for e in log
                ]
            )
            st.dataframe(log_df, width="stretch", hide_index=True)
            if st.button("Reset to Original Dataset", key="btn_log_reset"):
                reset_to_original()
                st.success("Dataset reset to original upload.")
                st.rerun()
