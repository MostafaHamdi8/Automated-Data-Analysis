"""Professional ReportLab PDF Analysis Report Generator (all 12 required sections)."""

from __future__ import annotations

import io
from datetime import datetime
from typing import Any, Dict, List, Optional

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (
    HRFlowable,
    Image,
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from modules.data_analysis import (
    compute_categorical_summary,
    compute_correlation_matrix,
    compute_numerical_summary,
    get_top_correlations,
)
from modules.data_loader import get_column_type_summary
from modules.data_quality import assess_data_quality
from modules.utils import format_bytes, get_effective_types, group_columns_by_type
from modules.visualizations import (
    render_missing_bar_png,
    render_quality_subscores_png,
    render_static_chart_png,
)

PRIMARY = colors.HexColor("#1E3A8A")
ACCENT = colors.HexColor("#2563EB")
TEAL = colors.HexColor("#0D9488")
LIGHT_BG = colors.HexColor("#F8FAFC")
ALT_ROW = colors.HexColor("#F1F5F9")
BORDER = colors.HexColor("#CBD5E1")
TEXT_DARK = colors.HexColor("#0F172A")
TEXT_MUTED = colors.HexColor("#475569")
GOOD_COLOR = colors.HexColor("#16A34A")
WARN_COLOR = colors.HexColor("#D97706")
BAD_COLOR = colors.HexColor("#DC2626")


def _safe_text(val: Any, max_len: int = 120) -> str:
    """Escape XML-sensitive chars for ReportLab Paragraphs."""
    s = str(val) if val is not None else "N/A"
    if len(s) > max_len:
        s = s[: max_len - 3] + "..."
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _df_to_table(
    df: pd.DataFrame,
    max_rows: int = 18,
    max_cols: int = 9,
    col_widths: Optional[List[float]] = None,
    font_size: float = 7.2,
) -> Table:
    """Convert a pandas DataFrame into a cleanly styled ReportLab Table."""
    sub = df.iloc[:max_rows, :max_cols].copy()
    headers = [Paragraph(f"<b>{_safe_text(c, 24)}</b>", ParagraphStyle("th", fontSize=font_size, textColor=colors.white, leading=font_size + 2)) for c in sub.columns]
    data = [headers]
    cell_style = ParagraphStyle("td", fontSize=font_size, textColor=TEXT_DARK, leading=font_size + 2)
    for _, row in sub.iterrows():
        data.append([Paragraph(_safe_text(v, 36), cell_style) for v in row.tolist()])

    if col_widths is None:
        avail_w = A4[0] - 3.0 * cm
        col_widths = [avail_w / max(len(sub.columns), 1)] * len(sub.columns)

    tbl = Table(data, colWidths=col_widths, repeatRows=1)
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), PRIMARY),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, ALT_ROW]),
                ("GRID", (0, 0), (-1, -1), 0.35, BORDER),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                ("LEFTPADDING", (0, 0), (-1, -1), 4),
                ("RIGHTPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    return tbl


def _png_to_image(png_bytes: bytes, max_width_cm: float = 17.0, max_height_cm: float = 9.5) -> Image:
    """Wrap PNG bytes into a proportionally scaled ReportLab Image."""
    img = Image(io.BytesIO(png_bytes))
    iw, ih = img.imageWidth, img.imageHeight
    max_w = max_width_cm * cm
    max_h = max_height_cm * cm
    scale = min(max_w / max(iw, 1), max_h / max(ih, 1))
    img.drawWidth = iw * scale
    img.drawHeight = ih * scale
    return img


def _page_footer(canvas, doc):
    """Draw a subtle footer with report title and page number."""
    canvas.saveState()
    canvas.setStrokeColor(BORDER)
    canvas.setLineWidth(0.5)
    canvas.line(1.5 * cm, 1.3 * cm, A4[0] - 1.5 * cm, 1.3 * cm)
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(TEXT_MUTED)
    canvas.drawString(1.5 * cm, 0.85 * cm, "Automated Data Analysis & Visualization Platform — Analysis Report")
    canvas.drawRightString(A4[0] - 1.5 * cm, 0.85 * cm, f"Page {doc.page}")
    canvas.restoreState()


def generate_pdf_report(
    df: pd.DataFrame,
    meta: Dict[str, Any],
    effective_types: Optional[Dict[str, str]] = None,
    quality_report: Optional[Dict[str, Any]] = None,
    cleaning_log: Optional[List[Dict[str, Any]]] = None,
    preprocessing_log: Optional[List[Dict[str, Any]]] = None,
    selected_charts: Optional[List[Dict[str, Any]]] = None,
    include_auto_charts: bool = True,
    report_title: Optional[str] = None,
) -> bytes:
    """
    Generate a complete, professional 12-section PDF analysis report:
      1. Dataset overview
      2. Dataset dimensions
      3. Column information
      4. Missing values analysis
      5. Duplicate records analysis
      6. Outlier analysis
      7. Descriptive statistics
      8. Correlation analysis
      9. Selected visualizations
      10. Data quality assessment
      11. Cleaning and preprocessing operations performed
      12. Final conclusions and recommendations
    """
    if df is None or df.empty:
        raise ValueError("Cannot generate a PDF report for an empty dataset.")

    eff_types = effective_types or get_effective_types(df)
    grouped = group_columns_by_type(eff_types)
    quality = quality_report or assess_data_quality(df, eff_types)
    summary = quality["summary"]
    clean_log = cleaning_log or []
    prep_log = preprocessing_log or []
    dataset_name = meta.get("filename", "Uploaded Dataset")

    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=A4,
        leftMargin=1.5 * cm,
        rightMargin=1.5 * cm,
        topMargin=1.5 * cm,
        bottomMargin=1.9 * cm,
        title=report_title or f"Analysis Report - {dataset_name}",
    )

    styles = getSampleStyleSheet()
    h1_style = ParagraphStyle("H1Custom", parent=styles["Heading1"], fontSize=14, textColor=PRIMARY, spaceBefore=12, spaceAfter=5, leading=17)
    h2_style = ParagraphStyle("H2Custom", parent=styles["Heading2"], fontSize=11, textColor=ACCENT, spaceBefore=8, spaceAfter=3, leading=14)
    body_style = ParagraphStyle("BodyCustom", parent=styles["BodyText"], fontSize=9.2, textColor=TEXT_DARK, leading=13, spaceAfter=5)
    muted_style = ParagraphStyle("MutedCustom", parent=styles["BodyText"], fontSize=8.2, textColor=TEXT_MUTED, leading=11, spaceAfter=4)
    bullet_style = ParagraphStyle("BulletCustom", parent=body_style, leftIndent=12, bulletIndent=4, spaceAfter=3)

    story: List[Any] = []
    avail_w = A4[0] - 3.0 * cm

    # --- Cover / Header Banner ---
    banner_data = [
        [
            Paragraph(
                f"<font size=19 color='white'><b>{_safe_text(report_title or 'Automated Data Analysis Report', 65)}</b></font><br/>"
                f"<font size=10 color='#DBEAFE'>Dataset: {_safe_text(dataset_name, 70)}  |  Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}</font>",
                ParagraphStyle("BannerText", leading=24),
            )
        ]
    ]
    banner = Table(banner_data, colWidths=[avail_w])
    banner.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), PRIMARY),
                ("TOPPADDING", (0, 0), (-1, -1), 16),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 16),
                ("LEFTPADDING", (0, 0), (-1, -1), 16),
                ("RIGHTPADDING", (0, 0), (-1, -1), 16),
            ]
        )
    )
    story.append(banner)
    story.append(Spacer(1, 0.45 * cm))

    # KPI Banner Strip
    score = quality.get("score", 0.0)
    score_color = "#16A34A" if score >= 90 else "#0D9488" if score >= 75 else "#D97706" if score >= 60 else "#DC2626"
    kpi_items = [
        ("ROWS", f"{summary['rows']:,}", "#2563EB"),
        ("COLUMNS", f"{summary['columns']:,}", "#0D9488"),
        ("MISSING %", f"{summary['missing_pct']:.2f}%", "#D97706" if summary["missing_pct"] > 0 else "#16A34A"),
        ("DUPLICATES", f"{summary['duplicate_rows']:,}", "#DC2626" if summary["duplicate_rows"] > 0 else "#16A34A"),
        ("QUALITY SCORE", f"{score:.1f}/100", score_color),
    ]
    kpi_cells = [
        Paragraph(
            f"<font size=7.2 color='#64748B'><b>{lbl}</b></font><br/><font size=13 color='{clr}'><b>{val}</b></font>",
            ParagraphStyle("kpi", alignment=1, leading=16),
        )
        for lbl, val, clr in kpi_items
    ]
    kpi_tbl = Table([kpi_cells], colWidths=[avail_w / 5.0] * 5)
    kpi_tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), LIGHT_BG),
                ("BOX", (0, 0), (-1, -1), 0.6, BORDER),
                ("INNERGRID", (0, 0), (-1, -1), 0.5, BORDER),
                ("TOPPADDING", (0, 0), (-1, -1), 8),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
            ]
        )
    )
    story.append(kpi_tbl)
    story.append(Spacer(1, 0.35 * cm))

    # 1. Dataset Overview
    story.append(Paragraph("1. Dataset Overview", h1_style))
    story.append(HRFlowable(width="100%", thickness=1, color=ACCENT, spaceAfter=6))
    story.append(
        Paragraph(
            f"This report presents an automated analytical assessment of <b>{_safe_text(dataset_name, 80)}</b> "
            f"({meta.get('format', 'Tabular')} format). The dataset comprises <b>{summary['rows']:,}</b> observations "
            f"across <b>{summary['columns']:,}</b> attributes, occupying approximately "
            f"<b>{format_bytes(summary['memory_bytes'])}</b> in memory. Its overall automated data quality rating is "
            f"<b>{quality['grade']} ({score:.1f}/100)</b>.",
            body_style,
        )
    )

    # 2. Dataset Dimensions
    story.append(Paragraph("2. Dataset Dimensions & Column Composition", h1_style))
    story.append(HRFlowable(width="100%", thickness=0.6, color=BORDER, spaceAfter=6))
    dim_df = pd.DataFrame(
        [
            {"Metric": "Total Rows", "Value": f"{summary['rows']:,}"},
            {"Metric": "Total Columns", "Value": f"{summary['columns']:,}"},
            {"Metric": "Total Cells", "Value": f"{summary['rows'] * summary['columns']:,}"},
            {"Metric": "Numerical Columns", "Value": str(summary["numerical_cols"])},
            {"Metric": "Categorical Columns", "Value": str(summary["categorical_cols"])},
            {"Metric": "Datetime Columns", "Value": str(summary["datetime_cols"])},
            {"Metric": "Boolean Columns", "Value": str(summary["boolean_cols"])},
            {"Metric": "Memory Footprint", "Value": format_bytes(summary["memory_bytes"])},
        ]
    )
    story.append(_df_to_table(dim_df, max_rows=10, col_widths=[avail_w * 0.55, avail_w * 0.45], font_size=8.4))
    story.append(Spacer(1, 0.25 * cm))

    # 3. Column Information
    story.append(Paragraph("3. Column Information & Schema Profile", h1_style))
    story.append(HRFlowable(width="100%", thickness=0.6, color=BORDER, spaceAfter=6))
    schema_df = get_column_type_summary(df, eff_types)
    story.append(_df_to_table(schema_df.drop(columns=["Sample Values"], errors="ignore"), max_rows=28, max_cols=7, font_size=7.3))
    if len(schema_df) > 28:
        story.append(Paragraph(f"<i>Showing first 28 of {len(schema_df)} columns.</i>", muted_style))

    story.append(PageBreak())

    # 4. Missing Values Analysis
    story.append(Paragraph("4. Missing Values Analysis", h1_style))
    story.append(HRFlowable(width="100%", thickness=0.6, color=BORDER, spaceAfter=6))
    missing_tbl = quality["missing_table"]
    if summary["missing_cells"] == 0:
        story.append(Paragraph("No missing values were detected anywhere in the dataset (100% complete).", body_style))
    else:
        story.append(
            Paragraph(
                f"Detected <b>{summary['missing_cells']:,}</b> missing cell(s) "
                f"(<b>{summary['missing_pct']:.2f}%</b> of all cells). Below are the columns with the highest missingness:",
                body_style,
            )
        )
        story.append(_df_to_table(missing_tbl[missing_tbl["Missing Count"] > 0], max_rows=18, font_size=7.8))
        miss_png = render_missing_bar_png(missing_tbl, max_cols=10)
        if miss_png:
            story.append(Spacer(1, 0.25 * cm))
            story.append(_png_to_image(miss_png, max_width_cm=16.5, max_height_cm=7.0))

    # 5. Duplicate Records Analysis
    story.append(Paragraph("5. Duplicate Records Analysis", h1_style))
    story.append(HRFlowable(width="100%", thickness=0.6, color=BORDER, spaceAfter=6))
    if summary["duplicate_rows"] == 0:
        story.append(Paragraph("No exact duplicate rows were found in the dataset.", body_style))
    else:
        story.append(
            Paragraph(
                f"Found <b>{summary['duplicate_rows']:,}</b> exact duplicate row(s), representing "
                f"<b>{summary['duplicate_pct']:.2f}%</b> of total records. Deduplication is recommended unless repeated entries represent valid events.",
                body_style,
            )
        )

    # 6. Outlier Analysis
    story.append(Paragraph("6. Outlier Analysis (IQR Method)", h1_style))
    story.append(HRFlowable(width="100%", thickness=0.6, color=BORDER, spaceAfter=6))
    out_tbl = quality["outlier_table"]
    if out_tbl.empty:
        story.append(Paragraph("No numerical columns available for IQR outlier detection.", body_style))
    elif summary["outlier_cells"] == 0:
        story.append(Paragraph("No statistical outliers (beyond 1.5 × IQR) were detected in numerical columns.", body_style))
    else:
        story.append(
            Paragraph(
                f"Total IQR outlier cells detected: <b>{summary['outlier_cells']:,}</b> "
                f"(<b>{summary['outlier_rate']:.2f}%</b> of numerical observations).",
                body_style,
            )
        )
        story.append(_df_to_table(out_tbl, max_rows=18, max_cols=8, font_size=7.3))

    # 7. Descriptive Statistics
    story.append(Paragraph("7. Descriptive Statistics", h1_style))
    story.append(HRFlowable(width="100%", thickness=0.6, color=BORDER, spaceAfter=6))
    num_summary = compute_numerical_summary(df, columns=grouped["numerical"])
    if not num_summary.empty:
        story.append(Paragraph("Numerical Features", h2_style))
        compact_cols = [c for c in ["Column", "Count", "Mean", "Median", "Std Dev", "Min", "Q1 (25%)", "Q3 (75%)", "Max"] if c in num_summary.columns]
        story.append(_df_to_table(num_summary[compact_cols], max_rows=20, max_cols=9, font_size=7.1))
        story.append(Spacer(1, 0.25 * cm))
    cat_summary = compute_categorical_summary(df, columns=grouped["categorical"] + grouped["boolean"])
    if not cat_summary.empty:
        story.append(Paragraph("Categorical & Boolean Features", h2_style))
        story.append(_df_to_table(cat_summary, max_rows=20, max_cols=7, font_size=7.4))

    story.append(PageBreak())

    # 8. Correlation Analysis
    story.append(Paragraph("8. Correlation Analysis", h1_style))
    story.append(HRFlowable(width="100%", thickness=0.6, color=BORDER, spaceAfter=6))
    corr_matrix = compute_correlation_matrix(df, columns=grouped["numerical"], method="pearson")
    if corr_matrix.empty:
        story.append(Paragraph("At least two non-constant numerical columns are required to compute correlations.", body_style))
    else:
        top_pairs = get_top_correlations(corr_matrix, top_n=10)
        if not top_pairs.empty:
            story.append(Paragraph("Strongest pairwise Pearson correlations:", body_style))
            story.append(_df_to_table(top_pairs, max_rows=10, font_size=7.8))
            story.append(Spacer(1, 0.25 * cm))
        heatmap_png = render_static_chart_png(
            df,
            "Correlation Heatmap",
            eff_types,
            corr_cols=grouped["numerical"][:12],
            title="Pearson Correlation Heatmap",
            dpi=150,
        )
        story.append(_png_to_image(heatmap_png, max_width_cm=16.5, max_height_cm=9.2))

    # 9. Selected Visualizations
    story.append(Paragraph("9. Selected Visualizations", h1_style))
    story.append(HRFlowable(width="100%", thickness=0.6, color=BORDER, spaceAfter=6))
    rendered_any = False

    if selected_charts:
        for spec in selected_charts[:6]:
            try:
                png = render_static_chart_png(
                    df,
                    chart_type=spec["chart_type"],
                    effective_types=eff_types,
                    x_col=spec.get("x_col"),
                    y_col=spec.get("y_col"),
                    agg_func=spec.get("agg_func", "mean"),
                    title=spec.get("title"),
                    corr_method=spec.get("corr_method", "pearson"),
                    corr_cols=spec.get("corr_cols"),
                    dpi=150,
                )
                story.append(KeepTogether([_png_to_image(png, max_width_cm=16.0, max_height_cm=8.5), Spacer(1, 0.3 * cm)]))
                rendered_any = True
            except Exception:
                continue

    if not rendered_any and include_auto_charts:
        auto_specs = []
        if grouped["numerical"]:
            auto_specs.append({"chart_type": "Histogram", "x_col": grouped["numerical"][0], "title": f"Distribution of {grouped['numerical'][0]}"})
            auto_specs.append({"chart_type": "Box Plot", "x_col": grouped["numerical"][0], "title": f"Outlier Profile: {grouped['numerical'][0]}"})
        if grouped["categorical"]:
            auto_specs.append({"chart_type": "Bar Chart", "x_col": grouped["categorical"][0], "title": f"Top Categories: {grouped['categorical'][0]}"})
        for spec in auto_specs:
            try:
                png = render_static_chart_png(
                    df,
                    chart_type=spec["chart_type"],
                    effective_types=eff_types,
                    x_col=spec.get("x_col"),
                    title=spec.get("title"),
                    dpi=145,
                )
                story.append(KeepTogether([_png_to_image(png, max_width_cm=15.5, max_height_cm=7.8), Spacer(1, 0.25 * cm)]))
                rendered_any = True
            except Exception:
                continue

    if not rendered_any:
        story.append(Paragraph("No charts were selected or available for rendering.", body_style))

    story.append(PageBreak())

    # 10. Data Quality Assessment
    story.append(Paragraph("10. Data Quality Assessment", h1_style))
    story.append(HRFlowable(width="100%", thickness=0.6, color=BORDER, spaceAfter=6))
    story.append(
        Paragraph(
            f"Overall Quality Score: <b>{score:.1f} / 100 ({quality['grade']})</b>. "
            f"Constant columns detected: <b>{len(quality['constant_columns'])}</b>. "
            f"Potential type consistency flags: <b>{len(quality['type_issues'])}</b>.",
            body_style,
        )
    )
    sub_png = render_quality_subscores_png(quality["subscores"])
    story.append(_png_to_image(sub_png, max_width_cm=16.0, max_height_cm=6.8))
    story.append(Spacer(1, 0.2 * cm))

    if quality["issues"]:
        story.append(Paragraph("Identified Quality Issues", h2_style))
        for issue in quality["issues"][:10]:
            sev = issue.get("severity", "info").upper()
            story.append(Paragraph(f"• <b>[{sev}] {issue.get('category', '')}:</b> {_safe_text(issue.get('message', ''), 180)}", bullet_style))

    # 11. Cleaning & Preprocessing Operations Performed
    story.append(Paragraph("11. Cleaning & Preprocessing Operations Performed", h1_style))
    story.append(HRFlowable(width="100%", thickness=0.6, color=BORDER, spaceAfter=6))
    if not clean_log and not prep_log:
        story.append(Paragraph("No data cleaning or preprocessing transformations have been applied yet. Report reflects the current working copy.", body_style))
    else:
        if clean_log:
            story.append(Paragraph("Cleaning Audit Log", h2_style))
            c_df = pd.DataFrame(
                [
                    {
                        "Timestamp": e.get("timestamp", ""),
                        "Operation": e.get("operation", ""),
                        "Rows": f"{e.get('rows_before', '')} → {e.get('rows_after', '')}",
                        "Details": e.get("details", ""),
                    }
                    for e in clean_log
                ]
            )
            story.append(_df_to_table(c_df, max_rows=20, col_widths=[avail_w * 0.20, avail_w * 0.24, avail_w * 0.14, avail_w * 0.42], font_size=7.3))
            story.append(Spacer(1, 0.2 * cm))
        if prep_log:
            story.append(Paragraph("Preprocessing Audit Log", h2_style))
            p_df = pd.DataFrame(
                [
                    {
                        "Timestamp": e.get("timestamp", ""),
                        "Step": e.get("step", ""),
                        "Shape After": e.get("shape_after", ""),
                        "Details": e.get("details", ""),
                    }
                    for e in prep_log
                ]
            )
            story.append(_df_to_table(p_df, max_rows=20, col_widths=[avail_w * 0.20, avail_w * 0.22, avail_w * 0.15, avail_w * 0.43], font_size=7.3))

    # 12. Final Conclusions & Recommendations
    story.append(Paragraph("12. Final Conclusions & Recommendations", h1_style))
    story.append(HRFlowable(width="100%", thickness=0.6, color=BORDER, spaceAfter=6))
    story.append(
        Paragraph(
            f"The dataset <b>{_safe_text(dataset_name, 80)}</b> currently achieves a data quality score of "
            f"<b>{score:.1f}/100 ({quality['grade']})</b> across {summary['rows']:,} rows and {summary['columns']:,} columns.",
            body_style,
        )
    )
    for rec in quality.get("recommendations", []):
        if isinstance(rec, dict):
            prio = rec.get("priority", "low").upper()
            text = rec.get("text", "")
            story.append(Paragraph(f"• <b>[{prio} PRIORITY]</b> {_safe_text(text, 220)}", bullet_style))
        else:
            story.append(Paragraph(f"• {_safe_text(rec, 220)}", bullet_style))

    doc.build(story, onFirstPage=_page_footer, onLaterPages=_page_footer)
    buf.seek(0)
    return buf.getvalue()
