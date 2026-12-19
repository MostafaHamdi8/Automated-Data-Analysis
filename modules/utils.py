"""Shared utilities for session state management, formatting, and UI helpers."""

from __future__ import annotations

import hashlib
import html
from datetime import datetime
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import streamlit as st


SEMANTIC_TYPES = ["numerical", "categorical", "datetime", "boolean"]

TYPE_LABELS = {
    "numerical": "Numerical",
    "categorical": "Categorical",
    "datetime": "Datetime",
    "boolean": "Boolean",
}

TYPE_COLORS = {
    "numerical": "#2563EB",
    "categorical": "#0D9488",
    "datetime": "#7C3AED",
    "boolean": "#D97706",
}


def format_number(value: Any, decimals: int = 2) -> str:
    """Format numeric values cleanly for display."""
    if value is None or (isinstance(value, float) and (np.isnan(value) or np.isinf(value))):
        return "N/A"
    if isinstance(value, (int, np.integer)):
        return f"{int(value):,}"
    if isinstance(value, (float, np.floating)):
        if abs(value) >= 1_000_000_000:
            return f"{value / 1_000_000_000:,.{decimals}f}B"
        if abs(value) >= 1_000_000:
            return f"{value / 1_000_000:,.{decimals}f}M"
        if abs(value) >= 1000:
            return f"{value:,.{decimals}f}"
        if value == int(value):
            return f"{int(value):,}"
        return f"{value:.{decimals}f}"
    return str(value)


def format_bytes(num_bytes: float) -> str:
    """Format byte counts into a human-readable string."""
    size = float(max(num_bytes, 0))
    for unit in ["B", "KB", "MB", "GB"]:
        if size < 1024.0 or unit == "GB":
            return f"{size:.2f} {unit}" if unit != "B" else f"{int(size)} B"
        size /= 1024.0
    return f"{size:.2f} GB"


def format_pct(value: float, decimals: int = 1) -> str:
    """Format a percentage value."""
    if value is None or np.isnan(value):
        return "0.0%"
    return f"{value:.{decimals}f}%"


def dataframe_memory_bytes(df: pd.DataFrame) -> int:
    """Compute deep memory usage of a DataFrame in bytes."""
    if df is None or df.empty:
        return 0
    return int(df.memory_usage(deep=True).sum())


def dataframe_fingerprint(df: pd.DataFrame, extra: str = "") -> str:
    """Return a fast, deterministic fingerprint for cache keying."""
    if df is None:
        return "none"
    h = hashlib.md5()
    h.update(f"{df.shape}|{list(df.columns)}|{list(df.dtypes)}|{extra}".encode("utf-8", errors="ignore"))
    if not df.empty:
        sample = pd.concat([df.head(5), df.tail(5)], axis=0) if len(df) > 10 else df
        h.update(str(sample.isna().sum().to_dict()).encode("utf-8", errors="ignore"))
        try:
            row_hashes = pd.util.hash_pandas_object(sample, index=False).values
            h.update(row_hashes.tobytes())
        except Exception:
            h.update(repr(sample.values[:5]).encode("utf-8", errors="ignore"))
    return h.hexdigest()


def safe_str(val: Any) -> str:
    """Convert any value safely to an HTML-escaped string."""
    return html.escape(str(val))


def now_timestamp() -> str:
    """Return current formatted timestamp."""
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def init_session_state() -> None:
    """Initialize all required Streamlit session state keys safely."""
    defaults: Dict[str, Any] = {
        "original_df": None,
        "working_df": None,
        "cleaned_df": None,
        "preprocessed_df": None,
        "dataset_meta": {},
        "detected_types": {},
        "type_issues": [],
        "type_overrides": {},
        "cleaning_log": [],
        "preprocessing_log": [],
        "active_filters": {},
        "saved_charts": [],
        "selected_columns": [],
        "analysis_cache": {},
        "data_version": 0,
        "upload_signature": None,
        "current_page": "Dashboard",
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def load_dataframe_into_state(
    df: pd.DataFrame,
    meta: Dict[str, Any],
    detected_types: Dict[str, str],
    type_issues: List[Dict[str, str]],
    upload_signature: Optional[str] = None,
) -> None:
    """Store a newly loaded dataset cleanly across session state."""
    clean_copy = df.copy(deep=True)
    st.session_state["original_df"] = clean_copy
    st.session_state["working_df"] = clean_copy.copy(deep=True)
    st.session_state["cleaned_df"] = clean_copy.copy(deep=True)
    st.session_state["preprocessed_df"] = None
    st.session_state["dataset_meta"] = dict(meta)
    st.session_state["detected_types"] = dict(detected_types)
    st.session_state["type_issues"] = list(type_issues)
    st.session_state["type_overrides"] = {}
    st.session_state["cleaning_log"] = []
    st.session_state["preprocessing_log"] = []
    st.session_state["active_filters"] = {}
    st.session_state["saved_charts"] = []
    st.session_state["selected_columns"] = list(df.columns)
    st.session_state["analysis_cache"] = {}
    st.session_state["data_version"] = int(st.session_state.get("data_version", 0)) + 1
    st.session_state["upload_signature"] = upload_signature


def reset_to_original() -> None:
    """Restore the working and cleaned datasets from the untouched original copy."""
    if st.session_state.get("original_df") is None:
        return
    orig = st.session_state["original_df"].copy(deep=True)
    st.session_state["working_df"] = orig
    st.session_state["cleaned_df"] = orig.copy(deep=True)
    st.session_state["preprocessed_df"] = None
    st.session_state["type_overrides"] = {}
    st.session_state["cleaning_log"] = []
    st.session_state["preprocessing_log"] = []
    st.session_state["active_filters"] = {}
    st.session_state["saved_charts"] = []
    st.session_state["analysis_cache"] = {}
    st.session_state["data_version"] = int(st.session_state.get("data_version", 0)) + 1


def get_effective_types(
    df: pd.DataFrame,
    detected_types: Optional[Dict[str, str]] = None,
    type_overrides: Optional[Dict[str, str]] = None,
) -> Dict[str, str]:
    """Return effective semantic type per column, honoring user overrides."""
    detected = detected_types or {}
    overrides = type_overrides or {}
    effective: Dict[str, str] = {}
    for col in df.columns:
        if col in overrides and overrides[col] in SEMANTIC_TYPES:
            effective[col] = overrides[col]
        elif col in detected and detected[col] in SEMANTIC_TYPES:
            effective[col] = detected[col]
        else:
            effective[col] = infer_basic_semantic_type(df[col])
    return effective


def infer_basic_semantic_type(series: pd.Series) -> str:
    """Fallback single-column semantic type inference based on pandas dtype."""
    if pd.api.types.is_bool_dtype(series):
        return "boolean"
    if pd.api.types.is_datetime64_any_dtype(series):
        return "datetime"
    if pd.api.types.is_numeric_dtype(series):
        return "numerical"
    return "categorical"


def group_columns_by_type(effective_types: Dict[str, str]) -> Dict[str, List[str]]:
    """Group column names by semantic type."""
    grouped: Dict[str, List[str]] = {t: [] for t in SEMANTIC_TYPES}
    for col, col_type in effective_types.items():
        if col_type in grouped:
            grouped[col_type].append(col)
        else:
            grouped["categorical"].append(col)
    return grouped


def sanitize_arrow_df(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure a DataFrame renders cleanly in Streamlit's PyArrow table widget."""
    display_df = df.copy()
    for col in display_df.columns:
        if display_df[col].dtype == "object":
            # Mixed object types (e.g. int + str) can break Arrow serialization.
            non_null = display_df[col].dropna()
            if not non_null.empty:
                types = {type(v) for v in non_null.head(200)}
                if len(types) > 1:
                    display_df[col] = display_df[col].astype("string")
    return display_df


def render_page_header(title: str, subtitle: str) -> None:
    """Render a consistent page header."""
    st.markdown(
        f"""
        <div class="page-header">
            <h1 class="page-title">{safe_str(title)}</h1>
            <p class="page-subtitle">{safe_str(subtitle)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(
    label: str,
    value: str,
    subtitle: str = "",
    accent: str = "blue",
) -> str:
    """Return HTML markup for a styled KPI card."""
    sub_html = f'<div class="kpi-sub">{safe_str(subtitle)}</div>' if subtitle else ""
    return f"""
        <div class="kpi-card kpi-accent-{safe_str(accent)}">
            <div class="kpi-label">{safe_str(label)}</div>
            <div class="kpi-value">{safe_str(value)}</div>
            {sub_html}
        </div>
    """


def render_empty_state(title: str, description: str) -> None:
    """Render a helpful empty state card when no dataset is loaded."""
    st.markdown(
        f"""
        <div class="empty-state">
            <h3>{safe_str(title)}</h3>
            <p>{safe_str(description)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def has_dataset() -> bool:
    """Return True if a non-None dataset is loaded in session state."""
    return st.session_state.get("working_df") is not None


def get_active_df() -> Optional[pd.DataFrame]:
    """Return the active working DataFrame (or None)."""
    return st.session_state.get("working_df")


def get_active_filtered_df() -> Optional[pd.DataFrame]:
    """Return the working DataFrame with any active filters applied."""
    from modules.filtering import apply_filters

    df = get_active_df()
    if df is None:
        return None
    filters = st.session_state.get("active_filters") or {}
    if not filters:
        return df
    eff_types = get_effective_types(
        df,
        st.session_state.get("detected_types"),
        st.session_state.get("type_overrides"),
    )
    filtered, _ = apply_filters(df, filters, eff_types)
    return filtered


def get_quality_label_and_color(score: float) -> tuple[str, str]:
    """Return human-readable quality grade and CSS accent name."""
    if score >= 90:
        return "Excellent", "green"
    if score >= 75:
        return "Good", "teal"
    if score >= 60:
        return "Fair", "amber"
    return "Needs Attention", "red"
