"""Data Preprocessing page: imputation, encoding, scaling with strict type validation and non-destructive output."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from modules.preprocessing import (
    apply_label_encoding,
    apply_missing_imputation,
    apply_onehot_encoding,
    apply_scaling,
)
from modules.utils import (
    get_active_df,
    has_dataset,
    render_empty_state,
    render_page_header,
    sanitize_arrow_df,
)


def _get_prep_source() -> pd.DataFrame:
    """Return current preprocessed_df if initialized, else a fresh copy of working_df."""
    prep = st.session_state.get("preprocessed_df")
    if prep is not None:
        return prep
    return get_active_df().copy(deep=True)


def _commit_prep(new_df: pd.DataFrame, log_entry: dict) -> None:
    """Save preprocessing result separately without touching original_df or working_df."""
    st.session_state["preprocessed_df"] = new_df.copy(deep=True)
    st.session_state["preprocessing_log"] = list(st.session_state.get("preprocessing_log", [])) + [log_entry]


def render() -> None:
    """Render the ML Data Preprocessing pipeline page."""
    render_page_header(
        "Data Preprocessing",
        "Prepare your dataset for machine learning with imputation, encoding, and scaling. Original and cleaned copies remain untouched.",
    )

    if not has_dataset():
        render_empty_state(
            "No Dataset Loaded",
            "Upload a CSV or Excel dataset from the sidebar to configure preprocessing steps.",
        )
        return

    base_df = get_active_df()
    prep_df = _get_prep_source()
    assert base_df is not None and prep_df is not None

    num_cols = [c for c in prep_df.columns if pd.api.types.is_numeric_dtype(prep_df[c]) and not pd.api.types.is_bool_dtype(prep_df[c])]
    cat_cols = [
        c for c in prep_df.columns
        if not (pd.api.types.is_numeric_dtype(prep_df[c]) and not pd.api.types.is_bool_dtype(prep_df[c]))
        and not pd.api.types.is_datetime64_any_dtype(prep_df[c])
    ]
    missing_cols = [c for c in prep_df.columns if prep_df[c].isna().any()]

    # Status metrics
    s1, s2, s3, s4 = st.columns(4)
    s1.metric("Working Shape", f"{base_df.shape[0]:,} × {base_df.shape[1]:,}")
    s2.metric("Preprocessed Shape", f"{prep_df.shape[0]:,} × {prep_df.shape[1]:,}")
    s3.metric("Missing Cells (Prep)", f"{int(prep_df.isna().sum().sum()):,}")
    s4.metric("Steps Applied", len(st.session_state.get("preprocessing_log", [])))

    if st.session_state.get("preprocessed_df") is not None:
        if st.button("Reset Preprocessed Copy to Working Dataset"):
            st.session_state["preprocessed_df"] = None
            st.session_state["preprocessing_log"] = []
            st.success("Preprocessed copy cleared.")
            st.rerun()

    tab_imp, tab_enc, tab_scale, tab_preview = st.tabs(
        ["Missing Data Imputation", "Categorical Encoding", "Feature Scaling", "Result Preview & Log"]
    )

    # ---- TAB 1: Imputation ----
    with tab_imp:
        if not missing_cols:
            st.success("No missing values remain in the preprocessing copy.")
        else:
            st.info(f"Columns with missing values ({len(missing_cols)}): {', '.join(missing_cols[:10])}")
            ic1, ic2 = st.columns([2, 1.5])
            with ic1:
                imp_cols = st.multiselect("Columns to impute", missing_cols, default=missing_cols[:1], key="prep_imp_cols")
            with ic2:
                imp_strat = st.selectbox("Strategy", ["median", "mean", "most_frequent", "constant"], key="prep_imp_strat")
            imp_const = st.text_input("Constant value", key="prep_imp_const") if imp_strat == "constant" else None
            if st.button("Apply Imputation", type="primary", key="btn_prep_imp"):
                try:
                    out_df, entry = apply_missing_imputation(prep_df, imp_cols, imp_strat, imp_const)
                    _commit_prep(out_df, entry)
                    st.success(entry["details"])
                    st.rerun()
                except Exception as exc:
                    st.error(f"Imputation error: {exc}")

    # ---- TAB 2: Encoding ----
    with tab_enc:
        if not cat_cols:
            st.info("No categorical or boolean columns available to encode.")
        else:
            st.markdown("#### Label Encoding")
            le_cols = st.multiselect("Columns for Label Encoding", cat_cols, key="prep_le_cols")
            if st.button("Apply Label Encoding", type="primary", key="btn_prep_le"):
                try:
                    out_df, entry = apply_label_encoding(prep_df, le_cols)
                    _commit_prep(out_df, entry)
                    st.success(entry["details"])
                    st.rerun()
                except Exception as exc:
                    st.error(f"Label Encoding failed: {exc}")

            st.markdown("---")
            st.markdown("#### One-Hot Encoding")
            st.caption("High-cardinality columns exceeding the limit are automatically skipped to avoid memory explosion.")
            oh_c1, oh_c2, oh_c3 = st.columns([2, 1, 1])
            with oh_c1:
                oh_cols = st.multiselect("Columns for One-Hot Encoding", cat_cols, key="prep_oh_cols")
            with oh_c2:
                drop_first = st.checkbox("Drop first dummy", value=False, key="prep_oh_drop")
            with oh_c3:
                max_cats = st.number_input("Max unique values", 2, 200, 30, key="prep_oh_max")
            if st.button("Apply One-Hot Encoding", type="primary", key="btn_prep_oh"):
                try:
                    out_df, entry = apply_onehot_encoding(prep_df, oh_cols, drop_first=drop_first, max_categories=int(max_cats))
                    _commit_prep(out_df, entry)
                    st.success(entry["details"])
                    st.rerun()
                except Exception as exc:
                    st.error(f"One-Hot Encoding failed: {exc}")

    # ---- TAB 3: Scaling ----
    with tab_scale:
        if not num_cols:
            st.info("No numerical columns available for scaling.")
        else:
            st.caption("Scalers strictly accept numerical columns. Categorical, boolean, and datetime columns are automatically excluded.")
            sc1, sc2 = st.columns([2, 1.4])
            with sc1:
                scale_cols = st.multiselect("Numerical columns to scale", num_cols, default=num_cols[:min(4, len(num_cols))], key="prep_scale_cols")
            with sc2:
                scaler_choice = st.selectbox(
                    "Scaler",
                    ["standard", "minmax"],
                    format_func=lambda s: "StandardScaler (mean=0, std=1)" if s == "standard" else "MinMaxScaler (range 0–1)",
                    key="prep_scaler_type",
                )
            if st.button("Apply Scaler", type="primary", key="btn_prep_scale"):
                try:
                    out_df, entry = apply_scaling(prep_df, scale_cols, scaler_type=scaler_choice)
                    _commit_prep(out_df, entry)
                    st.success(entry["details"])
                    st.rerun()
                except Exception as exc:
                    st.error(f"Scaling failed: {exc}")

    # ---- TAB 4: Preview & Log ----
    with tab_preview:
        log = st.session_state.get("preprocessing_log", [])
        if log:
            st.markdown("#### Preprocessing Pipeline Log")
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "Timestamp": e.get("timestamp", ""),
                            "Step": e.get("step", ""),
                            "Shape After": e.get("shape_after", ""),
                            "Details": e.get("details", ""),
                        }
                        for e in log
                    ]
                ),
                width="stretch",
                hide_index=True,
            )
        else:
            st.info("No preprocessing steps applied yet. Preview below shows your current working copy.")

        st.markdown("#### Preprocessed Dataset Preview (First 20 Rows)")
        st.dataframe(sanitize_arrow_df(prep_df.head(20)), width="stretch")
