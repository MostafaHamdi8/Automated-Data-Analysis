"""Data Explorer page: preview, schema, auto type detection/overrides, column inspector, and dynamic filtering."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from modules.data_loader import get_column_type_summary
from modules.filtering import apply_filters, get_filter_bounds
from modules.utils import (
    SEMANTIC_TYPES,
    format_bytes,
    get_active_df,
    get_effective_types,
    group_columns_by_type,
    has_dataset,
    render_empty_state,
    render_page_header,
    sanitize_arrow_df,
)


def render() -> None:
    """Render the interactive Data Explorer page."""
    render_page_header(
        "Data Explorer",
        "Inspect rows, schema, auto-detected types, individual columns, and apply dynamic multi-column filters.",
    )

    if not has_dataset():
        render_empty_state(
            "Upload a Dataset to Explore",
            "Use the sidebar uploader to load any CSV or Excel (.xlsx/.xls) dataset, or try a built-in demo dataset.",
        )
        return

    df = get_active_df()
    assert df is not None
    eff_types = get_effective_types(
        df,
        st.session_state.get("detected_types"),
        st.session_state.get("type_overrides"),
    )
    grouped = group_columns_by_type(eff_types)
    meta = st.session_state.get("dataset_meta", {})

    # Quick dimensions strip
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Rows", f"{df.shape[0]:,}")
    m2.metric("Columns", f"{df.shape[1]:,}")
    m3.metric("Numerical", len(grouped["numerical"]))
    m4.metric("Categorical", len(grouped["categorical"]))
    m5.metric("Datetime / Bool", f"{len(grouped['datetime'])} / {len(grouped['boolean'])}")

    tab_preview, tab_schema, tab_inspect, tab_filter = st.tabs(
        ["Preview & Search", "Schema & Type Overrides", "Column Inspector", "Interactive Filtering"]
    )

    # ---- TAB 1: Preview & Search ----
    with tab_preview:
        active_filters = st.session_state.get("active_filters", {})
        if active_filters:
            filtered_df, descs = apply_filters(df, active_filters, eff_types)
            st.info(
                f"Active filters applied ({len(filtered_df):,} / {len(df):,} rows remaining): "
                + " · ".join(descs)
            )
            display_source = filtered_df
        else:
            display_source = df

        col_ctrl1, col_ctrl2, col_ctrl3 = st.columns([2, 1, 1])
        with col_ctrl1:
            search_query = st.text_input(
                "Search / filter column names",
                placeholder="Type keyword to filter columns...",
                key="explorer_col_search",
            )
        with col_ctrl2:
            view_mode = st.selectbox("Rows to show", ["First Rows (Head)", "Last Rows (Tail)", "Random Sample"], key="explorer_view_mode")
        with col_ctrl3:
            n_rows = st.number_input("Row count", min_value=5, max_value=min(500, max(len(display_source), 5)), value=min(15, max(len(display_source), 5)), step=5)

        if search_query.strip():
            q = search_query.strip().lower()
            matching_cols = [c for c in display_source.columns if q in c.lower()]
        else:
            matching_cols = list(display_source.columns)

        selected_cols = st.multiselect(
            "Visible columns",
            options=list(display_source.columns),
            default=matching_cols,
            key=f"explorer_vis_cols_{st.session_state.get('data_version', 0)}_{search_query}",
        )

        if not selected_cols:
            st.warning("No columns match your search/selection.")
        elif display_source.empty:
            st.warning("No rows available to display with the current filter settings.")
        else:
            sub = display_source[selected_cols]
            if view_mode.startswith("First"):
                st.dataframe(sanitize_arrow_df(sub.head(int(n_rows))), width="stretch")
            elif view_mode.startswith("Last"):
                st.dataframe(sanitize_arrow_df(sub.tail(int(n_rows))), width="stretch")
            else:
                sample_n = min(int(n_rows), len(sub))
                st.dataframe(sanitize_arrow_df(sub.sample(sample_n, random_state=42)), width="stretch")

        st.caption(
            f"Source: {meta.get('filename', 'Dataset')} · Format: {meta.get('format', 'N/A')} · "
            f"Memory: {format_bytes(int(df.memory_usage(deep=True).sum()))}"
        )

        with st.expander("Descriptive Statistics (Quick View)", expanded=False):
            try:
                st.dataframe(sanitize_arrow_df(display_source.describe(include="all").T.reset_index().rename(columns={"index": "Column"})), width="stretch", hide_index=True)
            except Exception as exc:
                st.warning(f"Could not compute descriptive summary: {exc}")

    # ---- TAB 2: Schema & Type Overrides ----
    with tab_schema:
        st.markdown("#### Automatic Column Type Classification")
        schema_df = get_column_type_summary(df, eff_types)
        st.dataframe(sanitize_arrow_df(schema_df), width="stretch", hide_index=True)

        type_issues = st.session_state.get("type_issues", [])
        if type_issues:
            st.markdown("#### Potentially Misclassified / Mixed Columns")
            st.dataframe(pd.DataFrame(type_issues), width="stretch", hide_index=True)
        else:
            st.success("All column data types appear consistent.")

        st.markdown("#### Manual Semantic Type Override")
        st.caption("Override how any column is treated across filtering, EDA, visualizations, and quality checks.")
        ov_c1, ov_c2, ov_c3 = st.columns([2, 1.5, 1])
        with ov_c1:
            ov_col = st.selectbox("Column", list(df.columns), key="override_col")
        with ov_c2:
            current_t = eff_types.get(ov_col, "categorical")
            ov_type = st.selectbox(
                "Semantic type",
                SEMANTIC_TYPES,
                index=SEMANTIC_TYPES.index(current_t) if current_t in SEMANTIC_TYPES else 0,
                key="override_type",
            )
        with ov_c3:
            st.write("")
            st.write("")
            if st.button("Apply Override", width="stretch"):
                overrides = dict(st.session_state.get("type_overrides", {}))
                overrides[ov_col] = ov_type
                st.session_state["type_overrides"] = overrides
                st.session_state["analysis_cache"] = {}
                st.success(f"Overrode '{ov_col}' as '{ov_type}'.")
                st.rerun()

        if st.session_state.get("type_overrides"):
            st.write("Current overrides:", st.session_state["type_overrides"])
            if st.button("Reset All Type Overrides"):
                st.session_state["type_overrides"] = {}
                st.session_state["analysis_cache"] = {}
                st.rerun()

    # ---- TAB 3: Single-Column Inspector ----
    with tab_inspect:
        col_name = st.selectbox("Select a column to inspect", list(df.columns), key="inspect_col")
        series = df[col_name]
        c_type = eff_types.get(col_name, "categorical")
        missing_n = int(series.isna().sum())
        missing_pct = (missing_n / len(df) * 100.0) if len(df) else 0.0
        n_unique = int(series.nunique(dropna=True))

        i1, i2, i3, i4 = st.columns(4)
        i1.metric("Semantic Type", c_type.title())
        i2.metric("Pandas Dtype", str(series.dtype))
        i3.metric("Missing", f"{missing_n:,} ({missing_pct:.1f}%)")
        i4.metric("Unique Values", f"{n_unique:,}")

        ic_left, ic_right = st.columns(2)
        with ic_left:
            st.markdown("**Top 10 Most Frequent Values**")
            vc = series.dropna().astype(str).value_counts().head(10).reset_index()
            vc.columns = ["Value", "Count"]
            vc["%"] = (vc["Count"] / max(int(series.notna().sum()), 1) * 100.0).round(2)
            st.dataframe(vc, width="stretch", hide_index=True)

        with ic_right:
            st.markdown("**Detailed Statistics**")
            if c_type == "numerical":
                num_s = pd.to_numeric(series, errors="coerce").dropna()
                if not num_s.empty:
                    stat_rows = [
                        ("Mean", round(float(num_s.mean()), 4)),
                        ("Median", round(float(num_s.median()), 4)),
                        ("Std Dev", round(float(num_s.std()), 4) if len(num_s) > 1 else 0.0),
                        ("Min", round(float(num_s.min()), 4)),
                        ("Q1 (25%)", round(float(num_s.quantile(0.25)), 4)),
                        ("Q3 (75%)", round(float(num_s.quantile(0.75)), 4)),
                        ("Max", round(float(num_s.max()), 4)),
                        ("Skewness", round(float(num_s.skew()), 4) if len(num_s) > 2 else 0.0),
                        ("Zeros Count", int((num_s == 0).sum())),
                        ("Negative Count", int((num_s < 0).sum())),
                    ]
                    st.dataframe(pd.DataFrame(stat_rows, columns=["Metric", "Value"]), width="stretch", hide_index=True)
            elif c_type == "datetime":
                dt_s = pd.to_datetime(series, errors="coerce").dropna()
                if not dt_s.empty:
                    stat_rows = [
                        ("Earliest Date", str(dt_s.min())),
                        ("Latest Date", str(dt_s.max())),
                        ("Span (Days)", int((dt_s.max() - dt_s.min()).days)),
                        ("Valid Dates", int(len(dt_s))),
                    ]
                    st.dataframe(pd.DataFrame(stat_rows, columns=["Metric", "Value"]), width="stretch", hide_index=True)
            else:
                lengths = series.dropna().astype(str).str.len()
                stat_rows = [
                    ("Non-null Count", f"{int(series.notna().sum()):,}"),
                    ("Cardinality Ratio", f"{(n_unique / max(int(series.notna().sum()), 1) * 100):.1f}%"),
                    ("Min String Length", str(int(lengths.min()) if not lengths.empty else 0)),
                    ("Max String Length", str(int(lengths.max()) if not lengths.empty else 0)),
                    ("Avg String Length", str(round(float(lengths.mean()), 1) if not lengths.empty else 0)),
                ]
                st.dataframe(pd.DataFrame(stat_rows, columns=["Metric", "Value"]), width="stretch", hide_index=True)

    # ---- TAB 4: Advanced Interactive Filtering ----
    with tab_filter:
        st.markdown("#### Dynamic Multi-Column Filtering")
        st.caption(
            "Filters apply globally across Dashboard, EDA, Visualization, and filtered exports without modifying your original dataset."
        )

        existing_filters = dict(st.session_state.get("active_filters", {}))
        default_filter_cols = [c for c in existing_filters.keys() if c in df.columns]
        filter_cols = st.multiselect(
            "Choose columns to filter by",
            options=list(df.columns),
            default=default_filter_cols,
            key=f"filter_col_picker_{st.session_state.get('data_version', 0)}",
        )

        pending_filters = {}
        for col in filter_cols:
            c_type = eff_types.get(col, "categorical")
            bounds = get_filter_bounds(df, col, c_type)
            if not bounds:
                continue

            with st.container(border=True):
                h_l, h_r = st.columns([3, 1])
                h_l.markdown(f"**{col}** (`{c_type}`)")
                inc_null = h_r.checkbox(
                    "Include nulls",
                    value=existing_filters.get(col, {}).get("include_nulls", True),
                    key=f"flt_null_{col}",
                    disabled=not bounds.get("has_nulls", False),
                )

                if c_type == "numerical":
                    lo, hi = bounds["min"], bounds["max"]
                    if lo == hi:
                        st.caption(f"Constant value: {lo}")
                        continue
                    prev = existing_filters.get(col, {})
                    cur_lo = float(max(lo, min(hi, prev.get("min", lo))))
                    cur_hi = float(max(lo, min(hi, prev.get("max", hi))))
                    sel_range = st.slider(
                        f"Range for {col}",
                        min_value=lo,
                        max_value=hi,
                        value=(cur_lo, cur_hi),
                        key=f"flt_num_{col}",
                    )
                    if sel_range[0] > lo or sel_range[1] < hi or not inc_null:
                        pending_filters[col] = {
                            "type": "numerical",
                            "min": sel_range[0],
                            "max": sel_range[1],
                            "include_nulls": inc_null,
                        }

                elif c_type == "datetime":
                    d_min, d_max = bounds["min"], bounds["max"]
                    prev = existing_filters.get(col, {})
                    cur_start = prev.get("start", d_min)
                    cur_end = prev.get("end", d_max)
                    sel_dates = st.date_input(
                        f"Date range for {col}",
                        value=(cur_start, cur_end),
                        min_value=d_min,
                        max_value=d_max,
                        key=f"flt_dt_{col}",
                    )
                    if isinstance(sel_dates, (list, tuple)) and len(sel_dates) == 2:
                        if sel_dates[0] > d_min or sel_dates[1] < d_max or not inc_null:
                            pending_filters[col] = {
                                "type": "datetime",
                                "start": sel_dates[0],
                                "end": sel_dates[1],
                                "include_nulls": inc_null,
                            }

                elif c_type == "boolean":
                    opts = bounds["values"]
                    prev_vals = existing_filters.get(col, {}).get("values", opts)
                    sel_vals = st.multiselect(
                        f"Values for {col}",
                        options=opts,
                        default=[v for v in prev_vals if v in opts],
                        key=f"flt_bool_{col}",
                    )
                    if sel_vals and len(sel_vals) < len(opts) or not inc_null:
                        pending_filters[col] = {
                            "type": "boolean",
                            "values": sel_vals,
                            "include_nulls": inc_null,
                        }

                else:
                    opts = bounds["values"]
                    if len(opts) > 250:
                        st.warning(f"'{col}' has {len(opts):,} unique categories; showing first 250 in dropdown.")
                        opts = opts[:250]
                    prev_vals = existing_filters.get(col, {}).get("values", [])
                    sel_vals = st.multiselect(
                        f"Select categories for {col}",
                        options=opts,
                        default=[v for v in prev_vals if v in opts],
                        key=f"flt_cat_{col}",
                    )
                    if sel_vals or not inc_null:
                        pending_filters[col] = {
                            "type": "categorical",
                            "values": sel_vals,
                            "include_nulls": inc_null,
                        }

        btn_c1, btn_c2, _ = st.columns([1.2, 1.2, 3])
        with btn_c1:
            if st.button("Apply Filters", type="primary", width="stretch"):
                st.session_state["active_filters"] = pending_filters
                st.success("Filters updated.")
                st.rerun()
        with btn_c2:
            if st.button("Reset All Filters", width="stretch"):
                st.session_state["active_filters"] = {}
                st.rerun()

        # Live preview of filtered dataset stats
        active = st.session_state.get("active_filters", {})
        if active:
            f_df, descs = apply_filters(df, active, eff_types)
            st.markdown("##### Filtered Dataset Summary")
            fc1, fc2, fc3 = st.columns(3)
            fc1.metric("Remaining Rows", f"{len(f_df):,}", f"{len(f_df) - len(df):+,} rows")
            fc2.metric("Retention %", f"{len(f_df) / max(len(df), 1) * 100:.1f}%")
            fc3.metric("Active Filters", len(descs))
            if not f_df.empty:
                st.dataframe(sanitize_arrow_df(f_df.head(20)), width="stretch")
