"""Export & Report Center: CSV, Excel, preprocessed dataset, Markdown report, visualizations, and full PDF report."""

from __future__ import annotations

import streamlit as st

from modules.data_analysis import compute_categorical_summary, compute_numerical_summary
from modules.data_quality import assess_data_quality
from modules.export import (
    build_markdown_analysis_report,
    dataframe_to_csv_bytes,
    dataframe_to_excel_bytes,
)
from modules.report_generator import generate_pdf_report
from modules.utils import (
    get_active_df,
    get_active_filtered_df,
    get_effective_types,
    group_columns_by_type,
    has_dataset,
    render_empty_state,
    render_page_header,
)
from modules.visualizations import render_static_chart_png


def render() -> None:
    """Render the Export & Reporting Center."""
    render_page_header(
        "Export & Download Center",
        "Download cleaned or preprocessed datasets, analysis summaries, chart images, and a complete 12-section PDF report.",
    )

    if not has_dataset():
        render_empty_state(
            "No Dataset Loaded",
            "Upload a CSV or Excel dataset from the sidebar to generate exports and PDF reports.",
        )
        return

    working_df = get_active_df()
    filtered_df = get_active_filtered_df()
    prep_df = st.session_state.get("preprocessed_df")
    meta = st.session_state.get("dataset_meta", {})
    raw_name = meta.get("filename", "dataset").rsplit(".", 1)[0].replace(" ", "_")

    assert working_df is not None and filtered_df is not None
    eff_types = get_effective_types(
        working_df,
        st.session_state.get("detected_types"),
        st.session_state.get("type_overrides"),
    )
    grouped = group_columns_by_type(eff_types)

    use_filtered = False
    if len(filtered_df) < len(working_df):
        use_filtered = st.toggle(
            f"Export active filtered subset ({len(filtered_df):,} of {len(working_df):,} rows)",
            value=True,
        )
    export_df = filtered_df if use_filtered else working_df

    quality = assess_data_quality(export_df, eff_types, st.session_state.get("type_issues", []))
    num_sum = compute_numerical_summary(export_df, columns=grouped["numerical"])
    cat_sum = compute_categorical_summary(export_df, columns=grouped["categorical"] + grouped["boolean"])

    # Section 1: Dataset Exports
    st.markdown("### 1. Dataset Downloads")
    d1, d2, d3 = st.columns(3)

    with d1:
        with st.container(border=True):
            st.markdown("**Cleaned / Working Dataset (CSV)**")
            st.caption(f"{export_df.shape[0]:,} rows × {export_df.shape[1]:,} cols")
            st.download_button(
                "Download CSV",
                data=dataframe_to_csv_bytes(export_df),
                file_name=f"{raw_name}_cleaned.csv",
                mime="text/csv",
                width="stretch",
                key="exp_clean_csv",
            )

    with d2:
        with st.container(border=True):
            st.markdown("**Cleaned Workbook (Excel)**")
            st.caption("Includes Data, Summary Stats, Missing & Outliers sheets")
            try:
                xl_bytes = dataframe_to_excel_bytes(
                    export_df,
                    sheet_name="Cleaned_Data",
                    extra_sheets={
                        "Numerical_Summary": num_sum,
                        "Categorical_Summary": cat_sum,
                        "Missing_Values": quality["missing_table"],
                        "Outliers_IQR": quality["outlier_table"],
                    },
                )
                st.download_button(
                    "Download Excel (.xlsx)",
                    data=xl_bytes,
                    file_name=f"{raw_name}_cleaned.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    width="stretch",
                    key="exp_clean_xl",
                )
            except Exception as exc:
                st.error(f"Excel export failed: {exc}")

    with d3:
        with st.container(border=True):
            st.markdown("**Preprocessed Dataset**")
            if prep_df is not None:
                st.caption(f"{prep_df.shape[0]:,} rows × {prep_df.shape[1]:,} cols")
                st.download_button(
                    "Download Preprocessed CSV",
                    data=dataframe_to_csv_bytes(prep_df),
                    file_name=f"{raw_name}_preprocessed.csv",
                    mime="text/csv",
                    width="stretch",
                    key="exp_prep_csv",
                )
                try:
                    prep_xl = dataframe_to_excel_bytes(prep_df, sheet_name="Preprocessed_Data")
                    st.download_button(
                        "Download Preprocessed Excel",
                        data=prep_xl,
                        file_name=f"{raw_name}_preprocessed.xlsx",
                        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                        width="stretch",
                        key="exp_prep_xl",
                    )
                except Exception as exc:
                    st.caption(f"Excel unavailable: {exc}")
            else:
                st.caption("Run a step on the Data Preprocessing page to enable preprocessed exports.")

    st.markdown("---")

    # Section 2: Analysis Reports (PDF + Markdown)
    st.markdown("### 2. Analysis Reports")
    r_left, r_right = st.columns([1.4, 1.0])

    with r_left:
        with st.container(border=True):
            st.markdown("**Complete PDF Analysis Report (12 Sections)**")
            st.caption(
                "Includes dataset overview, dimensions, column schema, missing values, duplicates, IQR outliers, "
                "descriptive stats, correlations, visualizations, quality score, operation logs, and recommendations."
            )
            custom_report_title = st.text_input(
                "Report title",
                value=f"Automated Analysis Report — {meta.get('filename', 'Dataset')}",
                key="exp_pdf_title",
            )
            include_auto = st.checkbox(
                "Include automatic overview charts (if fewer charts are pinned)",
                value=True,
                key="exp_pdf_auto",
            )
            saved_charts = st.session_state.get("saved_charts", [])
            if saved_charts:
                st.caption(f"Including {len(saved_charts)} pinned chart(s) from Visualization Studio.")

            if st.button("Generate PDF Report", type="primary", width="stretch", key="btn_gen_pdf"):
                with st.spinner("Rendering charts and compiling PDF report..."):
                    try:
                        pdf_bytes = generate_pdf_report(
                            df=export_df,
                            meta=meta,
                            effective_types=eff_types,
                            quality_report=quality,
                            cleaning_log=st.session_state.get("cleaning_log", []),
                            preprocessing_log=st.session_state.get("preprocessing_log", []),
                            selected_charts=saved_charts,
                            include_auto_charts=include_auto,
                            report_title=custom_report_title.strip() or None,
                        )
                        st.session_state["latest_pdf_bytes"] = pdf_bytes
                        st.session_state["latest_pdf_name"] = f"{raw_name}_analysis_report.pdf"
                        st.success(f"PDF report generated ({len(pdf_bytes) / 1024:.1f} KB).")
                    except Exception as exc:
                        st.error(f"PDF generation failed: {exc}")

            if st.session_state.get("latest_pdf_bytes"):
                st.download_button(
                    "Download Generated PDF Report",
                    data=st.session_state["latest_pdf_bytes"],
                    file_name=st.session_state.get("latest_pdf_name", "analysis_report.pdf"),
                    mime="application/pdf",
                    width="stretch",
                    key="dl_pdf_report",
                )

    with r_right:
        with st.container(border=True):
            st.markdown("**Markdown Summary Report**")
            st.caption("Lightweight text report ideal for GitHub READMEs, docs, or quick sharing.")
            md_bytes = build_markdown_analysis_report(
                meta=meta,
                quality_report=quality,
                num_summary=num_sum,
                cat_summary=cat_sum,
                cleaning_log=st.session_state.get("cleaning_log", []),
                preprocessing_log=st.session_state.get("preprocessing_log", []),
            )
            st.download_button(
                "Download Markdown Report (.md)",
                data=md_bytes,
                file_name=f"{raw_name}_analysis_report.md",
                mime="text/markdown",
                width="stretch",
                key="exp_md_report",
            )

    # Section 3: Quick Pinned Chart Downloads
    saved_charts = st.session_state.get("saved_charts", [])
    if saved_charts:
        st.markdown("---")
        st.markdown("### 3. Pinned Visualizations Export")
        for i, spec in enumerate(saved_charts):
            cc1, cc2 = st.columns([3, 1])
            cc1.markdown(f"**{i + 1}. {spec['chart_type']}** — {spec.get('title', '')}")
            try:
                png = render_static_chart_png(
                    export_df,
                    chart_type=spec["chart_type"],
                    effective_types=eff_types,
                    x_col=spec.get("x_col"),
                    y_col=spec.get("y_col"),
                    agg_func=spec.get("agg_func", "mean"),
                    title=spec.get("title"),
                    corr_method=spec.get("corr_method", "pearson"),
                    corr_cols=spec.get("corr_cols"),
                    dpi=170,
                )
                cc2.download_button(
                    "Download PNG",
                    data=png,
                    file_name=f"chart_{i + 1}_{spec['chart_type'].lower().replace(' ', '_')}.png",
                    mime="image/png",
                    key=f"exp_chart_png_{i}",
                    width="stretch",
                )
            except Exception as exc:
                cc2.caption(f"Unavailable ({exc})")
