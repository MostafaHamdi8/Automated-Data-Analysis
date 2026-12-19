"""Exploratory Data Analysis (EDA) page: stats, distributions, group-by, correlations, and relationship tests."""

from __future__ import annotations

import streamlit as st

from modules.data_analysis import (
    analyze_relationship,
    compute_categorical_summary,
    compute_correlation_matrix,
    compute_frequency_distribution,
    compute_groupby_aggregation,
    compute_numerical_summary,
    get_top_correlations,
)
from modules.utils import (
    get_active_filtered_df,
    get_effective_types,
    group_columns_by_type,
    has_dataset,
    render_empty_state,
    render_page_header,
    sanitize_arrow_df,
)
from modules.visualizations import build_plotly_chart


def render() -> None:
    """Render the interactive Exploratory Data Analysis page."""
    render_page_header(
        "Exploratory Data Analysis (EDA)",
        "Automated statistical profiling, frequency distributions, group-by aggregations, correlation analysis, and hypothesis tests.",
    )

    if not has_dataset():
        render_empty_state(
            "No Dataset Loaded",
            "Upload a CSV or Excel dataset from the sidebar to run automated exploratory analysis.",
        )
        return

    df = get_active_filtered_df()
    if df is None or df.empty:
        st.warning("No rows available (check active filters in Data Explorer).")
        return

    eff_types = get_effective_types(
        df,
        st.session_state.get("detected_types"),
        st.session_state.get("type_overrides"),
    )
    grouped = group_columns_by_type(eff_types)

    tab_stats, tab_dist, tab_group, tab_corr, tab_rel = st.tabs(
        ["Descriptive Statistics", "Frequency & Distributions", "Group-By & Aggregation", "Correlation Analysis", "Relationship Explorer"]
    )

    # ---- TAB 1: Descriptive Statistics ----
    with tab_stats:
        st.markdown("#### Numerical Statistics (Mean, Median, Mode, Std, Variance, Quartiles & Percentiles)")
        if grouped["numerical"]:
            sel_nums = st.multiselect(
                "Select numerical columns",
                options=grouped["numerical"],
                default=grouped["numerical"],
                key=f"eda_num_sel_{st.session_state.get('data_version', 0)}",
            )
            extra_pcts = st.multiselect(
                "Custom percentiles",
                options=[0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99],
                default=[0.05, 0.95],
                format_func=lambda p: f"P{int(round(p * 100))}",
            )
            if sel_nums:
                num_df = compute_numerical_summary(df, columns=sel_nums, percentiles=extra_pcts)
                st.dataframe(sanitize_arrow_df(num_df), width="stretch", hide_index=True)
        else:
            st.info("No numerical columns detected in this dataset.")

        st.markdown("#### Categorical & Boolean Summary")
        cat_cols = grouped["categorical"] + grouped["boolean"]
        if cat_cols:
            cat_df = compute_categorical_summary(df, columns=cat_cols)
            st.dataframe(sanitize_arrow_df(cat_df), width="stretch", hide_index=True)
        else:
            st.info("No categorical or boolean columns detected in this dataset.")

    # ---- TAB 2: Frequency & Distributions ----
    with tab_dist:
        d_col = st.selectbox("Select column to analyze distribution", list(df.columns), key="eda_dist_col")
        d_type = eff_types.get(d_col, "categorical")
        top_n = st.slider("Top values to display in frequency table", 5, 50, 15, key="eda_dist_topn")
        inc_miss = st.checkbox("Include missing values as '<Missing>'", value=False, key="eda_dist_miss")

        freq_df = compute_frequency_distribution(df, d_col, top_n=top_n, include_missing=inc_miss)
        left, right = st.columns([1.1, 1.3])
        with left:
            st.markdown(f"**Frequency Table: `{d_col}`**")
            st.dataframe(sanitize_arrow_df(freq_df), width="stretch", hide_index=True)
        with right:
            try:
                if d_type == "numerical":
                    fig = build_plotly_chart(df, "Histogram", eff_types, x_col=d_col, title=f"Distribution of {d_col}")
                else:
                    fig = build_plotly_chart(df, "Bar Chart", eff_types, x_col=d_col, top_n=top_n, title=f"Top {top_n} Values in {d_col}")
                st.plotly_chart(fig, width="stretch")
            except Exception as exc:
                st.warning(f"Could not render distribution chart: {exc}")

    # ---- TAB 3: Group-By & Aggregation ----
    with tab_group:
        st.markdown("#### Dynamic Group-By & Aggregation")
        gc1, gc2, gc3 = st.columns([1.6, 1.2, 1.5])
        with gc1:
            g_cols = st.multiselect(
                "Group by column(s)",
                options=list(df.columns),
                default=(grouped["categorical"][:1] or list(df.columns)[:1]),
                key=f"eda_grp_cols_{st.session_state.get('data_version', 0)}",
            )
        with gc2:
            default_target = grouped["numerical"][0] if grouped["numerical"] else df.columns[0]
            t_col = st.selectbox(
                "Target column",
                options=list(df.columns),
                index=list(df.columns).index(default_target),
                key="eda_grp_target",
            )
        with gc3:
            is_num_target = eff_types.get(t_col) == "numerical"
            agg_options = ["count", "sum", "mean", "median", "min", "max", "std", "var", "nunique"] if is_num_target else ["count", "nunique"]
            default_aggs = ["count", "mean", "median"] if is_num_target else ["count", "nunique"]
            aggs = st.multiselect("Aggregation functions", options=agg_options, default=default_aggs, key="eda_grp_aggs")

        if st.button("Run Group-By Analysis", type="primary", key="btn_run_groupby"):
            try:
                res_df = compute_groupby_aggregation(df, g_cols, t_col, aggs)
                st.dataframe(sanitize_arrow_df(res_df.head(200)), width="stretch", hide_index=True)
                st.caption(f"Showing {min(len(res_df), 200):,} of {len(res_df):,} group(s).")
            except Exception as exc:
                st.error(f"Group-by error: {exc}")

    # ---- TAB 4: Correlation Analysis ----
    with tab_corr:
        if len(grouped["numerical"]) < 2:
            st.info("Correlation analysis requires at least 2 numerical columns.")
        else:
            cc1, cc2 = st.columns([2, 1])
            with cc1:
                corr_cols = st.multiselect(
                    "Numerical columns to include",
                    options=grouped["numerical"],
                    default=grouped["numerical"][:12],
                    key=f"eda_corr_cols_{st.session_state.get('data_version', 0)}",
                )
            with cc2:
                corr_method = st.selectbox("Correlation method", ["pearson", "spearman", "kendall"], key="eda_corr_method")

            if len(corr_cols) < 2:
                st.warning("Select at least 2 numerical columns.")
            else:
                corr_matrix = compute_correlation_matrix(df, columns=corr_cols, method=corr_method)
                if corr_matrix.empty:
                    st.warning("Not enough non-constant numerical columns for correlation.")
                else:
                    fig_heat = build_plotly_chart(
                        df,
                        "Correlation Heatmap",
                        eff_types,
                        corr_method=corr_method,
                        corr_cols=corr_cols,
                    )
                    st.plotly_chart(fig_heat, width="stretch")

                    st.markdown("#### Strongest Correlated Pairs")
                    st.dataframe(get_top_correlations(corr_matrix, top_n=12), width="stretch", hide_index=True)

                    with st.expander("View Raw Correlation Matrix Table"):
                        st.dataframe(corr_matrix, width="stretch")

    # ---- TAB 5: Relationship Explorer ----
    with tab_rel:
        st.markdown("#### Automated Bivariate Relationship Analysis")
        st.caption(
            "Automatically selects Pearson/Spearman (num × num), Kruskal-Wallis (num × cat), "
            "Chi-Square (cat × cat), or monthly trend analysis (datetime × num)."
        )
        rc1, rc2 = st.columns(2)
        with rc1:
            col_a = st.selectbox("First column", list(df.columns), index=0, key="eda_rel_a")
        with rc2:
            col_b = st.selectbox("Second column", list(df.columns), index=min(1, len(df.columns) - 1), key="eda_rel_b")

        if col_a == col_b:
            st.warning("Please choose two different columns to compare.")
        else:
            type_a = eff_types.get(col_a, "categorical")
            type_b = eff_types.get(col_b, "categorical")
            try:
                rel = analyze_relationship(df, col_a, col_b, type_a, type_b)
                st.info(f"**{rel['method']}** — {rel['summary']}")
                if not rel["table"].empty:
                    st.dataframe(sanitize_arrow_df(rel["table"]), width="stretch", hide_index=True)
            except Exception as exc:
                st.error(f"Could not analyze relationship: {exc}")
