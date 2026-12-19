"""Dataset, analysis summary, and visualization export utilities."""

from __future__ import annotations

import io
from typing import Any, Dict, List, Optional

import pandas as pd
import plotly.graph_objects as go


def dataframe_to_csv_bytes(df: pd.DataFrame) -> bytes:
    """Serialize a DataFrame to UTF-8 CSV bytes."""
    return df.to_csv(index=False).encode("utf-8-sig")


def dataframe_to_excel_bytes(
    df: pd.DataFrame,
    sheet_name: str = "Data",
    extra_sheets: Optional[Dict[str, pd.DataFrame]] = None,
) -> bytes:
    """Serialize a DataFrame (and optional extra analysis sheets) to XLSX bytes."""
    buf = io.BytesIO()
    safe_main = sheet_name[:31] if sheet_name else "Data"
    export_df = df.copy()
    # Excel doesn't support timezone-aware datetimes cleanly
    for col in export_df.columns:
        if isinstance(export_df[col].dtype, pd.DatetimeTZDtype):
            export_df[col] = export_df[col].dt.tz_localize(None)

    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        export_df.to_excel(writer, index=False, sheet_name=safe_main)
        if extra_sheets:
            for sname, sdf in extra_sheets.items():
                if sdf is not None and not sdf.empty:
                    clean_name = str(sname).replace("/", "_").replace("\\", "_")[:31]
                    sdf.to_excel(writer, index=False, sheet_name=clean_name)
    buf.seek(0)
    return buf.getvalue()


def plotly_figure_to_html_bytes(fig: go.Figure) -> bytes:
    """Export an interactive Plotly figure as standalone HTML bytes."""
    html_str = fig.to_html(include_plotlyjs="cdn", full_html=True)
    return html_str.encode("utf-8")


def build_markdown_analysis_report(
    meta: Dict[str, Any],
    quality_report: Dict[str, Any],
    num_summary: pd.DataFrame,
    cat_summary: pd.DataFrame,
    cleaning_log: List[Dict[str, Any]],
    preprocessing_log: List[Dict[str, Any]],
) -> bytes:
    """Generate a structured Markdown analysis summary report."""
    summary = quality_report.get("summary", {})
    lines = [
        f"# Automated Data Analysis Report: {meta.get('filename', 'Dataset')}",
        "",
        "## 1. Dataset Overview",
        f"- **Rows:** {summary.get('rows', 0):,}",
        f"- **Columns:** {summary.get('columns', 0):,}",
        f"- **Numerical Columns:** {summary.get('numerical_cols', 0)}",
        f"- **Categorical Columns:** {summary.get('categorical_cols', 0)}",
        f"- **Datetime Columns:** {summary.get('datetime_cols', 0)}",
        f"- **Boolean Columns:** {summary.get('boolean_cols', 0)}",
        f"- **Missing Cells:** {summary.get('missing_cells', 0):,} ({summary.get('missing_pct', 0):.2f}%)",
        f"- **Duplicate Rows:** {summary.get('duplicate_rows', 0):,} ({summary.get('duplicate_pct', 0):.2f}%)",
        f"- **Overall Data Quality Score:** {quality_report.get('score', 0):.1f}/100 ({quality_report.get('grade', 'N/A')})",
        "",
        "## 2. Quality Subscores",
    ]
    for k, v in quality_report.get("subscores", {}).items():
        lines.append(f"- **{k}:** {v:.1f}/100")

    lines.extend(["", "## 3. Recommendations"])
    for rec in quality_report.get("recommendations", []):
        text = rec["text"] if isinstance(rec, dict) else str(rec)
        lines.append(f"- {text}")

    if num_summary is not None and not num_summary.empty:
        lines.extend(["", "## 4. Numerical Summary Statistics", "", num_summary.to_markdown(index=False) if _has_tabulate() else num_summary.to_string(index=False)])

    if cat_summary is not None and not cat_summary.empty:
        lines.extend(["", "## 5. Categorical Summary Statistics", "", cat_summary.to_markdown(index=False) if _has_tabulate() else cat_summary.to_string(index=False)])

    if cleaning_log:
        lines.extend(["", "## 6. Cleaning Operations Performed"])
        for entry in cleaning_log:
            lines.append(f"- `{entry.get('timestamp', '')}` **{entry.get('operation', '')}**: {entry.get('details', '')}")

    if preprocessing_log:
        lines.extend(["", "## 7. Preprocessing Operations Performed"])
        for entry in preprocessing_log:
            lines.append(f"- `{entry.get('timestamp', '')}` **{entry.get('step', '')}**: {entry.get('details', '')}")

    return "\n".join(lines).encode("utf-8")


def _has_tabulate() -> bool:
    try:
        import tabulate  # noqa: F401
        return True
    except ImportError:
        return False
