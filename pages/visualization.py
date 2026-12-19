"""Interactive Visualization Studio supporting all 7 chart types, validation, customization, and PNG/HTML exports."""

from __future__ import annotations

import streamlit as st

from modules.export import plotly_figure_to_html_bytes
from modules.utils import (
    get_active_filtered_df,
    get_effective_types,
    group_columns_by_type,
    has_dataset,
    render_empty_state,
    render_page_header,
)
from modules.visualizations import (
    CHART_TYPES,
    PALETTES,
    build_plotly_chart,
    render_static_chart_png,
    validate_chart_config,
)


def render() -> None:
    """Render the interactive Visualization Studio."""
    render_page_header(
        "Visualization Studio",
        "Build interactive, publication-ready Plotly charts dynamically with validation, customization, and PNG/HTML downloads.",
    )

    if not has_dataset():
        render_empty_state(
            "No Dataset Loaded",
            "Upload a CSV or Excel dataset from the sidebar to start creating visualizations.",
        )
        return

    df = get_active_filtered_df()
    if df is None or df.empty:
        st.warning("No rows available to plot (check your active filters in Data Explorer).")
        return

    eff_types = get_effective_types(
        df,
        st.session_state.get("detected_types"),
        st.session_state.get("type_overrides"),
    )
    grouped = group_columns_by_type(eff_types)
    all_cols = list(df.columns)

    ctrl_col, chart_col = st.columns([1.0, 2.25], gap="large")

    with ctrl_col:
        with st.container(border=True):
            st.markdown("#### Chart Configuration")
            chart_type = st.selectbox("Chart Type", CHART_TYPES, key="viz_chart_type")

            x_col = None
            y_col = None
            color_col = None
            corr_cols = None
            corr_method = "pearson"
            agg_func = "mean"
            nbins = 30
            top_n = 15
            show_trendline = False

            if chart_type == "Correlation Heatmap":
                if len(grouped["numerical"]) < 2:
                    st.warning("Need at least 2 numerical columns for a correlation heatmap.")
                    corr_cols = []
                else:
                    corr_cols = st.multiselect(
                        "Numerical columns",
                        options=grouped["numerical"],
                        default=grouped["numerical"][:12],
                        key=f"viz_corr_cols_{st.session_state.get('data_version', 0)}",
                    )
                    corr_method = st.selectbox("Method", ["pearson", "spearman", "kendall"], key="viz_corr_method")

            elif chart_type == "Histogram":
                opts = grouped["numerical"] or all_cols
                x_col = st.selectbox("Column (numerical)", opts, key="viz_hist_x")
                nbins = st.slider("Number of bins", 5, 100, 30, key="viz_hist_bins")
                c_opts = ["None"] + grouped["categorical"] + grouped["boolean"]
                sel_color = st.selectbox("Color group (optional)", c_opts, key="viz_hist_color")
                color_col = None if sel_color == "None" else sel_color

            elif chart_type == "Bar Chart":
                x_col = st.selectbox("Category / X-axis", grouped["categorical"] + grouped["boolean"] + grouped["numerical"], key="viz_bar_x")
                y_opts = ["Count (Frequency)"] + grouped["numerical"]
                sel_y = st.selectbox("Y-axis metric", y_opts, key="viz_bar_y")
                y_col = None if sel_y == "Count (Frequency)" else sel_y
                if y_col:
                    agg_func = st.selectbox("Aggregation", ["mean", "sum", "median", "min", "max", "count"], key="viz_bar_agg")
                c_opts = ["None"] + [c for c in (grouped["categorical"] + grouped["boolean"]) if c != x_col]
                sel_color = st.selectbox("Color split (optional)", c_opts, key="viz_bar_color")
                color_col = None if sel_color == "None" else sel_color
                top_n = st.slider("Max categories", 3, 40, 15, key="viz_bar_topn")

            elif chart_type == "Pie Chart":
                opts = grouped["categorical"] + grouped["boolean"] or all_cols
                x_col = st.selectbox("Category column", opts, key="viz_pie_x")
                y_opts = ["Count (Frequency)"] + grouped["numerical"]
                sel_y = st.selectbox("Values (optional sum)", y_opts, key="viz_pie_y")
                y_col = None if sel_y == "Count (Frequency)" else sel_y
                top_n = st.slider("Max slices", 3, 20, 10, key="viz_pie_topn")

            elif chart_type == "Box Plot":
                num_opts = grouped["numerical"] or all_cols
                cat_opts = ["None"] + grouped["categorical"] + grouped["boolean"]
                sel_group = st.selectbox("Group by category (optional)", cat_opts, key="viz_box_grp")
                if sel_group == "None":
                    x_col = st.selectbox("Numerical column", num_opts, key="viz_box_x")
                else:
                    x_col = sel_group
                    y_col = st.selectbox("Numerical Y-axis", num_opts, key="viz_box_y")
                    top_n = st.slider("Max groups", 3, 25, 12, key="viz_box_topn")

            elif chart_type == "Scatter Plot":
                num_opts = grouped["numerical"] or all_cols
                x_col = st.selectbox("X-axis (numerical)", num_opts, index=0, key="viz_sc_x")
                y_col = st.selectbox("Y-axis (numerical)", num_opts, index=min(1, len(num_opts) - 1), key="viz_sc_y")
                c_opts = ["None"] + grouped["categorical"] + grouped["boolean"]
                sel_color = st.selectbox("Color group (optional)", c_opts, key="viz_sc_color")
                color_col = None if sel_color == "None" else sel_color
                show_trendline = st.checkbox("Show linear trendline", value=False, key="viz_sc_trend")

            elif chart_type == "Line Chart":
                x_opts = grouped["datetime"] + grouped["numerical"] + grouped["categorical"]
                x_col = st.selectbox("X-axis (time / ordered)", x_opts, key="viz_line_x")
                y_opts = grouped["numerical"] or all_cols
                y_col = st.selectbox("Y-axis (numerical)", y_opts, key="viz_line_y")
                agg_func = st.selectbox("Aggregation", ["mean", "sum", "median", "min", "max", "count"], key="viz_line_agg")
                c_opts = ["None"] + [c for c in (grouped["categorical"] + grouped["boolean"]) if c != x_col]
                sel_color = st.selectbox("Color series (optional)", c_opts, key="viz_line_color")
                color_col = None if sel_color == "None" else sel_color

            with st.expander("Customize Labels & Theme", expanded=False):
                custom_title = st.text_input("Custom chart title", placeholder="Leave blank for auto title", key="viz_title")
                custom_x = st.text_input("Custom X-axis label", placeholder="Auto", key="viz_xlabel")
                custom_y = st.text_input("Custom Y-axis label", placeholder="Auto", key="viz_ylabel")
                palette = st.selectbox("Color palette", list(PALETTES.keys()), key="viz_palette")

    with chart_col:
        valid, err_msg = validate_chart_config(chart_type, eff_types, x_col, y_col, corr_cols)
        if not valid:
            st.error(f"Incompatible selection: {err_msg}")
            st.info("Adjust the column selection in the left panel to match the chart requirements.")
            return

        try:
            fig = build_plotly_chart(
                df=df,
                chart_type=chart_type,
                effective_types=eff_types,
                x_col=x_col,
                y_col=y_col,
                color_col=color_col,
                agg_func=agg_func,
                top_n=top_n,
                nbins=nbins,
                title=custom_title.strip() or None,
                x_label=custom_x.strip() or None,
                y_label=custom_y.strip() or None,
                palette_name=palette,
                corr_method=corr_method,
                corr_cols=corr_cols,
                show_trendline=show_trendline,
            )
            st.plotly_chart(fig, width="stretch")

            # Export & PDF Pinning Row
            dl1, dl2, dl3 = st.columns(3)
            file_slug = chart_type.lower().replace(" ", "_")
            with dl1:
                html_bytes = plotly_figure_to_html_bytes(fig)
                st.download_button(
                    "Download Interactive HTML",
                    data=html_bytes,
                    file_name=f"{file_slug}.html",
                    mime="text/html",
                    width="stretch",
                )
            with dl2:
                try:
                    png_bytes = render_static_chart_png(
                        df=df,
                        chart_type=chart_type,
                        effective_types=eff_types,
                        x_col=x_col,
                        y_col=y_col,
                        agg_func=agg_func,
                        top_n=top_n,
                        nbins=nbins,
                        title=custom_title.strip() or None,
                        corr_method=corr_method,
                        corr_cols=corr_cols,
                        dpi=180,
                    )
                    st.download_button(
                        "Download High-DPI PNG",
                        data=png_bytes,
                        file_name=f"{file_slug}.png",
                        mime="image/png",
                        width="stretch",
                    )
                except Exception as exc:
                    st.caption(f"PNG export unavailable: {exc}")
            with dl3:
                if st.button("Pin Chart to PDF Report", width="stretch"):
                    saved = list(st.session_state.get("saved_charts", []))
                    spec = {
                        "chart_type": chart_type,
                        "x_col": x_col,
                        "y_col": y_col,
                        "agg_func": agg_func,
                        "title": custom_title.strip() or f"{chart_type}: {x_col or 'Correlations'}" + (f" vs {y_col}" if y_col else ""),
                        "corr_method": corr_method,
                        "corr_cols": corr_cols,
                    }
                    saved.append(spec)
                    st.session_state["saved_charts"] = saved
                    st.success(f"Pinned to PDF report ({len(saved)} chart(s) saved).")

        except Exception as exc:
            st.error(f"Could not render visualization: {exc}")

    # Pinned charts gallery summary
    saved_charts = st.session_state.get("saved_charts", [])
    if saved_charts:
        with st.expander(f"Charts Pinned for PDF Report ({len(saved_charts)})", expanded=False):
            for idx, spec in enumerate(saved_charts, start=1):
                st.markdown(f"{idx}. **{spec['chart_type']}** — {spec.get('title', '')}")
            if st.button("Clear Pinned Charts"):
                st.session_state["saved_charts"] = []
                st.rerun()
