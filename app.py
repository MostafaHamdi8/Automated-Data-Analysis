"""Main Streamlit entry point for the Automated Data Analysis & Visualization Platform."""

from __future__ import annotations

import hashlib
from pathlib import Path

import streamlit as st

from modules.data_loader import (
    DatasetLoadError,
    detect_column_types,
    generate_sample_retail_dataset,
    generate_sample_survey_dataset,
    get_excel_sheet_names,
    load_dataset_bytes,
)
from modules.utils import (
    format_bytes,
    init_session_state,
    load_dataframe_into_state,
    reset_to_original,
    safe_str,
)
from pages import (
    dashboard,
    data_cleaning,
    data_explorer,
    eda,
    export,
    preprocessing,
    visualization,
)

APP_DIR = Path(__file__).resolve().parent
CSS_PATH = APP_DIR / "assets" / "styles.css"

NAV_PAGES = [
    ("Dashboard", dashboard.render),
    ("Data Explorer", data_explorer.render),
    ("Data Cleaning", data_cleaning.render),
    ("EDA", eda.render),
    ("Visualization", visualization.render),
    ("Preprocessing", preprocessing.render),
    ("Export & Reports", export.render),
]


def _inject_custom_css() -> None:
    if CSS_PATH.exists():
        css = CSS_PATH.read_text(encoding="utf-8")
        st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


@st.cache_data(show_spinner=False)
def _cached_load_bytes(file_bytes: bytes, filename: str, sheet_name: str | int, csv_sep: str | None):
    df, meta = load_dataset_bytes(file_bytes, filename, sheet_name=sheet_name, csv_separator=csv_sep)
    detected_types, type_issues = detect_column_types(df)
    return df, meta, detected_types, type_issues


def _render_sidebar() -> str:
    """Render branding, dataset uploader, sample loaders, active dataset info, and navigation."""
    with st.sidebar:
        st.markdown(
            """
            <div class="brand-header">
                <div class="brand-mark">DA</div>
                <div>
                    <div class="brand-title">DataPulse Analytics</div>
                    <div class="brand-subtitle">Automated Data Platform</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Navigation
        page_names = [name for name, _ in NAV_PAGES]
        current = st.session_state.get("current_page", "Dashboard")
        idx = page_names.index(current) if current in page_names else 0
        selected_page = st.radio(
            "Navigation",
            page_names,
            index=idx,
            label_visibility="collapsed",
            key="sidebar_nav_radio",
        )
        st.session_state["current_page"] = selected_page

        st.markdown("---")

        # File Upload
        st.markdown("**Load Dataset**")
        uploaded = st.file_uploader(
            "Upload CSV or Excel file",
            type=["csv", "xlsx", "xls", "xlsm"],
            help="Supports dynamic CSV (auto-encoding) and Excel workbooks up to 200 MB.",
            label_visibility="collapsed",
        )

        if uploaded is not None:
            raw_bytes = uploaded.getvalue()
            sheet_choice: str | int = 0
            csv_sep: str | None = None

            if uploaded.name.lower().endswith((".xlsx", ".xlsm")):
                try:
                    sheets = get_excel_sheet_names(raw_bytes)
                    if len(sheets) > 1:
                        sheet_choice = st.selectbox("Excel sheet", sheets, key="sidebar_excel_sheet")
                    elif sheets:
                        sheet_choice = sheets[0]
                except DatasetLoadError as exc:
                    st.error(str(exc))
                    return selected_page
            elif uploaded.name.lower().endswith(".csv"):
                sep_opt = st.selectbox(
                    "CSV delimiter",
                    ["auto", ",", ";", "\\t", "|"],
                    index=0,
                    key="sidebar_csv_sep",
                )
                csv_sep = "\t" if sep_opt == "\\t" else sep_opt

            sig = hashlib.md5(raw_bytes[:65536]).hexdigest() + f"|{uploaded.name}|{len(raw_bytes)}|{sheet_choice}|{csv_sep}"
            if st.session_state.get("upload_signature") != sig:
                with st.spinner("Loading and profiling dataset..."):
                    try:
                        df, meta, d_types, t_issues = _cached_load_bytes(raw_bytes, uploaded.name, sheet_choice, csv_sep)
                        load_dataframe_into_state(df, meta, d_types, t_issues, upload_signature=sig)
                        st.session_state.pop("latest_pdf_bytes", None)
                        st.success(f"Loaded {meta['rows']:,} rows × {meta['columns']:,} cols.")
                    except DatasetLoadError as exc:
                        st.error(str(exc))
                    except Exception as exc:
                        st.error(f"Unexpected error while reading file: {exc}")

        # Quick Demo Dataset Loaders
        with st.expander("Try a sample dataset", expanded=(st.session_state.get("working_df") is None)):
            if st.button("Load Retail Sales Demo", width="stretch", key="btn_demo_retail"):
                demo_df = generate_sample_retail_dataset()
                d_types, t_issues = detect_column_types(demo_df)
                meta = {
                    "filename": "retail_sales_demo.csv",
                    "format": "Demo (Retail)",
                    "size_bytes": int(demo_df.memory_usage(deep=True).sum()),
                    "rows": len(demo_df),
                    "columns": demo_df.shape[1],
                }
                load_dataframe_into_state(demo_df, meta, d_types, t_issues, upload_signature="demo_retail")
                st.session_state.pop("latest_pdf_bytes", None)
                st.rerun()

            if st.button("Load Developer Survey Demo", width="stretch", key="btn_demo_survey"):
                demo_df = generate_sample_survey_dataset()
                d_types, t_issues = detect_column_types(demo_df)
                meta = {
                    "filename": "developer_survey_demo.csv",
                    "format": "Demo (Survey)",
                    "size_bytes": int(demo_df.memory_usage(deep=True).sum()),
                    "rows": len(demo_df),
                    "columns": demo_df.shape[1],
                }
                load_dataframe_into_state(demo_df, meta, d_types, t_issues, upload_signature="demo_survey")
                st.session_state.pop("latest_pdf_bytes", None)
                st.rerun()

        # Active dataset pill & Reset button
        active_df = st.session_state.get("working_df")
        if active_df is not None:
            meta = st.session_state.get("dataset_meta", {})
            fname = safe_str(meta.get("filename", "Dataset"))
            mem = format_bytes(int(active_df.memory_usage(deep=True).sum()))
            filter_count = len(st.session_state.get("active_filters", {}))
            filter_tag = f" · {filter_count} filter(s)" if filter_count else ""
            st.markdown(
                f"""
                <div class="dataset-pill">
                    <strong title="{fname}">{fname}</strong>
                    <span>{active_df.shape[0]:,} rows × {active_df.shape[1]:,} cols · {mem}{filter_tag}</span>
                </div>
                """,
                unsafe_allow_html=True,
            )
            has_changes = bool(
                st.session_state.get("cleaning_log")
                or st.session_state.get("preprocessing_log")
                or st.session_state.get("type_overrides")
                or st.session_state.get("active_filters")
            )
            if has_changes:
                if st.button("Reset to Original Data", width="stretch", key="sidebar_reset_btn"):
                    reset_to_original()
                    st.session_state.pop("latest_pdf_bytes", None)
                    st.toast("Original dataset restored.")
                    st.rerun()

    return selected_page


def main() -> None:
    st.set_page_config(
        page_title="DataPulse — Automated Data Analysis & Visualization Platform",
        page_icon="📊",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    init_session_state()
    _inject_custom_css()

    selected_page = _render_sidebar()
    page_map = dict(NAV_PAGES)
    renderer = page_map.get(selected_page, dashboard.render)

    try:
        renderer()
    except Exception as exc:
        st.error(f"An unexpected error occurred on the {selected_page} page: {exc}")
        st.caption("Please check your dataset or reset to the original copy from the sidebar.")


if __name__ == "__main__":
    main()
