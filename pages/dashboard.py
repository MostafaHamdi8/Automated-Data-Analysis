"""Dashboard overview page with KPIs, quality assessment, and interactive summary charts."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from modules.data_analysis import compute_categorical_summary, compute_numerical_summary
from modules.data_quality import assess_data_quality
from modules.utils import (
    dataframe_fingerprint,
    format_bytes,
    format_number,
    format_pct,
    get_active_filtered_df,
    get_effective_types,
    get_quality_label_and_color,
    group_columns_by_type,
    has_dataset,
    render_empty_state,
    render_kpi_card,
    render_page_header,
    sanitize_arrow_df,
)
from modules.visualizations import (
    build_missing_values_chart,
    build_plotly_chart,
    build_quality_gauge,
    build_type_breakdown_chart,
)


def _get_cached_quality(df: pd.DataFrame, eff_types: dict, type_issues: list) -> dict:
    """Cache quality assessment per dataset fingerprint to avoid recomputation."""
    key = "quality_" + dataframe_fingerprint(df, str(sorted(eff_types.items())))
    cache = st.session_state.setdefault("analysis_cache", {})
    if key not in cache:
        cache[key] = assess_data_quality(df, eff_types, type_issues)
    return cache[key]


def render() -> None:
    """Render the Executive Overview Dashboard."""
    render_page_header(
        "Overview Dashboard",
        "Automated health diagnostics, key statistics, and visual snapshots for your active dataset.",
    )

    if not has_dataset():
        render_empty_state(
            "No Dataset Loaded Yet",
            "Upload any CSV or Excel file from the sidebar — or click one of the sample datasets — "
            "to automatically profile, clean, explore, visualize, and report on your data.",
        )
        return

    df = get_active_filtered_df()
    full_df = st.session_state["working_df"]
    if df is None or df.empty:
        st.warning("Your active filters returned 0 rows. Reset or adjust filters in Data Explorer.")
        return

    if len(df) < len(full_df):
        st.info(
            f"Showing filtered view: **{len(df):,}** of **{len(full_df):,}** rows "
            f"({len(df) / max(len(full_df), 1) * 100:.1f}%). Clear filters in Data Explorer to view all rows."
        )

    eff_types = get_effective_types(
        df,
        st.session_state.get("detected_types"),
        st.session_state.get("type_overrides"),
    )
    grouped = group_columns_by_type(eff_types)
    quality = _get_cached_quality(df, eff_types, st.session_state.get("type_issues", []))
    summary = quality["summary"]
    score = quality["score"]
    grade, grade_accent = get_quality_label_and_color(score)

    # Row 1 KPIs
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(
            render_kpi_card("Total Rows", format_number(summary["rows"]), f"{summary['columns']:,} columns", "blue"),
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            render_kpi_card(
                "Column Breakdown",
                f"{summary['numerical_cols']} Num / {summary['categorical_cols']} Cat",
                f"{summary['datetime_cols']} datetime · {summary['boolean_cols']} boolean",
                "teal",
            ),
            unsafe_allow_html=True,
        )
    with c3:
        miss_accent = "green" if summary["missing_cells"] == 0 else ("amber" if summary["missing_pct"] < 10 else "red")
        st.markdown(
            render_kpi_card(
                "Missing Values",
                format_number(summary["missing_cells"]),
                f"{format_pct(summary['missing_pct'], 2)} of all cells",
                miss_accent,
            ),
            unsafe_allow_html=True,
        )
    with c4:
        st.markdown(
            render_kpi_card(
                "Quality Score",
                f"{score:.1f} / 100",
                f"{grade} · {format_bytes(summary['memory_bytes'])}",
                grade_accent,
            ),
            unsafe_allow_html=True,
        )

    st.write("")
    c5, c6, c7, c8 = st.columns(4)
    with c5:
        dup_accent = "green" if summary["duplicate_rows"] == 0 else ("amber" if summary["duplicate_pct"] < 5 else "red")
        st.markdown(
            render_kpi_card(
                "Duplicate Rows",
                format_number(summary["duplicate_rows"]),
                f"{format_pct(summary['duplicate_pct'], 2)} of records",
                dup_accent,
            ),
            unsafe_allow_html=True,
        )
    with c6:
        st.markdown(
            render_kpi_card(
                "IQR Outliers",
                format_number(summary["outlier_cells"]),
                f"{format_pct(summary['outlier_rate'], 2)} of numeric values",
                "amber" if summary["outlier_cells"] > 0 else "green",
            ),
            unsafe_allow_html=True,
        )
    with c7:
        st.markdown(
            render_kpi_card(
                "Memory Usage",
                format_bytes(summary["memory_bytes"]),
                f"{len(quality['constant_columns'])} constant column(s)",
                "slate",
            ),
            unsafe_allow_html=True,
        )
    with c8:
        ops_count = len(st.session_state.get("cleaning_log", [])) + len(st.session_state.get("preprocessing_log", []))
        st.markdown(
            render_kpi_card(
                "Applied Operations",
                str(ops_count),
                f"{len(st.session_state.get('cleaning_log', []))} cleaning · {len(st.session_state.get('preprocessing_log', []))} prep",
                "blue",
            ),
            unsafe_allow_html=True,
        )

    st.markdown("---")

    # Visual Health Row
    left_col, mid_col, right_col = st.columns([1.0, 1.05, 1.25])
    with left_col:
        st.plotly_chart(build_quality_gauge(score), width="stretch")
    with mid_col:
        st.plotly_chart(build_type_breakdown_chart(summary), width="stretch")
    with right_col:
        miss_fig = build_missing_values_chart(quality["missing_table"])
        if miss_fig is not None:
            st.plotly_chart(miss_fig, width="stretch")
        else:
            st.success("Zero missing values detected across every column — dataset is 100% complete.")
            # Show dimension subscores instead so layout stays balanced
            sub_df = pd.DataFrame(
                [{"Dimension": k, "Score": v} for k, v in quality["subscores"].items()]
            )
            st.dataframe(sub_df, width="stretch", hide_index=True)

    # Quality Subscores & Automated Recommendations
    with st.expander("Automated Data Quality Report & Recommendations", expanded=True):
        q_col1, q_col2 = st.columns([1, 1.4])
        with q_col1:
            st.markdown("**Quality Dimension Scores**")
            for dim, val in quality["subscores"].items():
                st.progress(min(max(val / 100.0, 0.0), 1.0), text=f"{dim}: {val:.1f} / 100")
            if quality["constant_columns"]:
                st.caption(f"Constant columns: {', '.join(quality['constant_columns'])}")
            if quality["high_cardinality_columns"]:
                st.caption(f"High-cardinality ID-like columns: {', '.join(quality['high_cardinality_columns'])}")
        with q_col2:
            st.markdown("**Actionable Recommendations**")
            for rec in quality["recommendations"]:
                prio = rec.get("priority", "low")
                text = rec.get("text", "")
                st.markdown(
                    f'<div class="rec-item rec-{prio}"><strong>{prio.upper()}:</strong> {text}</div>',
                    unsafe_allow_html=True,
                )

    st.markdown("---")

    # Interactive Overview Charts
    st.subheader("Quick Interactive Overview")
    ov1, ov2 = st.columns(2)
    with ov1:
        if grouped["numerical"]:
            sel_num = st.selectbox("Numerical distribution preview", grouped["numerical"], key="dash_num_col")
            try:
                fig_hist = build_plotly_chart(
                    df, "Histogram", eff_types, x_col=sel_num, title=f"Distribution of {sel_num}"
                )
                st.plotly_chart(fig_hist, width="stretch")
            except Exception as exc:
                st.warning(f"Could not render histogram: {exc}")
        else:
            st.info("No numerical columns detected for distribution preview.")
    with ov2:
        if grouped["categorical"] or grouped["boolean"]:
            cat_options = grouped["categorical"] + grouped["boolean"]
            sel_cat = st.selectbox("Category frequency preview", cat_options, key="dash_cat_col")
            try:
                fig_bar = build_plotly_chart(
                    df, "Bar Chart", eff_types, x_col=sel_cat, top_n=12, title=f"Top Categories in {sel_cat}"
                )
                st.plotly_chart(fig_bar, width="stretch")
            except Exception as exc:
                st.warning(f"Could not render bar chart: {exc}")
        elif len(grouped["numerical"]) >= 2:
            try:
                fig_corr = build_plotly_chart(
                    df, "Correlation Heatmap", eff_types, corr_cols=grouped["numerical"][:10]
                )
                st.plotly_chart(fig_corr, width="stretch")
            except Exception as exc:
                st.warning(f"Could not render correlation heatmap: {exc}")
        else:
            st.info("No categorical columns detected for frequency preview.")

    # Statistical Summary Tabs
    st.subheader("Statistical Summaries")
    tab_num, tab_cat = st.tabs(["Numerical Summary", "Categorical & Boolean Summary"])
    with tab_num:
        num_sum = compute_numerical_summary(df, columns=grouped["numerical"])
        if not num_sum.empty:
            st.dataframe(sanitize_arrow_df(num_sum), width="stretch", hide_index=True)
        else:
            st.info("No numerical columns available.")
    with tab_cat:
        cat_sum = compute_categorical_summary(df, columns=grouped["categorical"] + grouped["boolean"])
        if not cat_sum.empty:
            st.dataframe(sanitize_arrow_df(cat_sum), width="stretch", hide_index=True)
        else:
            st.info("No categorical or boolean columns available.")
