"""Interactive Plotly visualization studio + static Matplotlib/Seaborn PNG builders for exports and PDF."""

from __future__ import annotations

import io
from typing import Any, Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import seaborn as sns

from modules.data_analysis import compute_correlation_matrix

CHART_TYPES = [
    "Histogram",
    "Bar Chart",
    "Pie Chart",
    "Box Plot",
    "Scatter Plot",
    "Line Chart",
    "Correlation Heatmap",
]

PALETTES = {
    "Corporate Blue": ["#2563EB", "#0D9488", "#7C3AED", "#D97706", "#DC2626", "#059669", "#475569", "#0891B2"],
    "Viridis": px.colors.sequential.Viridis,
    "Teal & Slate": ["#0F766E", "#14B8A6", "#334155", "#64748B", "#0284C7", "#38BDF8"],
    "Warm Sunset": ["#EA580C", "#D97706", "#E11D48", "#7C2D12", "#F59E0B", "#FB7185"],
}


def validate_chart_config(
    chart_type: str,
    effective_types: Dict[str, str],
    x_col: Optional[str] = None,
    y_col: Optional[str] = None,
    num_cols: Optional[List[str]] = None,
) -> Tuple[bool, str]:
    """Validate that selected columns are compatible with the chosen chart type."""
    if chart_type not in CHART_TYPES:
        return False, f"Unsupported chart type '{chart_type}'."

    if chart_type == "Correlation Heatmap":
        chosen = num_cols or [c for c, t in effective_types.items() if t == "numerical"]
        if len(chosen) < 2:
            return False, "Correlation Heatmap requires at least 2 numerical columns."
        return True, ""

    if not x_col:
        return False, f"Please select a primary column for the {chart_type}."

    x_type = effective_types.get(x_col, "categorical")
    y_type = effective_types.get(y_col, "categorical") if y_col else None

    if chart_type == "Histogram":
        if x_type != "numerical":
            return False, f"Histogram requires a numerical column. '{x_col}' is detected as {x_type}."
    elif chart_type == "Pie Chart":
        if x_type == "numerical":
            return False, f"Pie Chart works best with categorical or boolean columns. '{x_col}' is numerical."
    elif chart_type == "Box Plot":
        if y_col:
            if y_type != "numerical":
                return False, f"Box Plot Y-axis must be numerical. '{y_col}' is {y_type}."
        else:
            if x_type != "numerical":
                return False, f"Single-column Box Plot requires a numerical column. '{x_col}' is {x_type}."
    elif chart_type == "Scatter Plot":
        if not y_col:
            return False, "Scatter Plot requires both X and Y columns."
        if x_type != "numerical" or y_type != "numerical":
            return False, f"Scatter Plot requires two numerical columns (got {x_type} and {y_type})."
    elif chart_type == "Line Chart":
        if not y_col:
            return False, "Line Chart requires both X and Y columns."
        if y_type != "numerical":
            return False, f"Line Chart Y-axis must be numerical. '{y_col}' is {y_type}."
        if x_type not in ("datetime", "numerical", "categorical"):
            return False, f"Line Chart X-axis '{x_col}' has an unsupported type ({x_type})."
    elif chart_type == "Bar Chart":
        if y_col and y_type != "numerical":
            return False, f"Bar Chart Y-axis must be numerical for aggregation. '{y_col}' is {y_type}."

    return True, ""


def _apply_plotly_style(fig: go.Figure, title: str, x_label: str = "", y_label: str = "", height: int = 460) -> go.Figure:
    """Apply clean, consistent analytics styling to any Plotly figure."""
    fig.update_layout(
        title=dict(text=title, font=dict(size=16, color="#0F172A"), x=0.01),
        template="plotly_white",
        height=height,
        margin=dict(l=48, r=28, t=58, b=48),
        font=dict(family="Inter, Segoe UI, sans-serif", size=12, color="#334155"),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        legend=dict(orientation="h", yanchor="bottom", y=-0.22, xanchor="left", x=0),
        hoverlabel=dict(bgcolor="#0F172A", font_color="#FFFFFF", font_size=12),
    )
    if x_label:
        fig.update_xaxes(title_text=x_label, gridcolor="#F1F5F9", linecolor="#CBD5E1")
    else:
        fig.update_xaxes(gridcolor="#F1F5F9", linecolor="#CBD5E1")
    if y_label:
        fig.update_yaxes(title_text=y_label, gridcolor="#F1F5F9", linecolor="#CBD5E1")
    else:
        fig.update_yaxes(gridcolor="#F1F5F9", linecolor="#CBD5E1")
    return fig


def build_plotly_chart(
    df: pd.DataFrame,
    chart_type: str,
    effective_types: Dict[str, str],
    x_col: Optional[str] = None,
    y_col: Optional[str] = None,
    color_col: Optional[str] = None,
    agg_func: str = "mean",
    top_n: int = 15,
    nbins: int = 30,
    title: Optional[str] = None,
    x_label: Optional[str] = None,
    y_label: Optional[str] = None,
    palette_name: str = "Corporate Blue",
    corr_method: str = "pearson",
    corr_cols: Optional[List[str]] = None,
    show_trendline: bool = False,
) -> go.Figure:
    """Build a dynamic, validated interactive Plotly chart."""
    colors = PALETTES.get(palette_name, PALETTES["Corporate Blue"])
    valid, msg = validate_chart_config(chart_type, effective_types, x_col, y_col, corr_cols)
    if not valid:
        raise ValueError(msg)

    plot_df = df.copy()

    if chart_type == "Histogram":
        plot_df[x_col] = pd.to_numeric(plot_df[x_col], errors="coerce")
        plot_df = plot_df.dropna(subset=[x_col])
        fig = px.histogram(
            plot_df,
            x=x_col,
            color=color_col if color_col and color_col in plot_df.columns else None,
            nbins=nbins,
            color_discrete_sequence=colors,
            marginal="box",
            opacity=0.88,
        )
        return _apply_plotly_style(fig, title or f"Distribution of {x_col}", x_label or x_col, y_label or "Count")

    if chart_type == "Bar Chart":
        if y_col:
            tmp = plot_df[[x_col, y_col] + ([color_col] if color_col and color_col not in (x_col, y_col) else [])].copy()
            tmp[y_col] = pd.to_numeric(tmp[y_col], errors="coerce")
            tmp = tmp.dropna(subset=[x_col, y_col])
            tmp[x_col] = tmp[x_col].astype(str)
            grp_keys = [x_col] + ([color_col] if color_col and color_col not in (x_col, y_col) else [])
            agg_df = getattr(tmp.groupby(grp_keys, observed=True)[y_col], agg_func)().reset_index()
            order = agg_df.groupby(x_col)[y_col].sum().sort_values(ascending=False).head(top_n).index
            agg_df = agg_df[agg_df[x_col].isin(order)]
            fig = px.bar(
                agg_df,
                x=x_col,
                y=y_col,
                color=color_col if color_col and color_col not in (x_col, y_col) else None,
                barmode="group",
                color_discrete_sequence=colors,
                category_orders={x_col: list(order)},
            )
            default_title = f"{agg_func.title()} of {y_col} by {x_col}"
            default_y = f"{agg_func.title()} ({y_col})"
        else:
            vc = plot_df[x_col].dropna().astype(str).value_counts().head(top_n).reset_index()
            vc.columns = [x_col, "Count"]
            fig = px.bar(
                vc,
                x=x_col,
                y="Count",
                color_discrete_sequence=colors,
            )
            default_title = f"Top {min(top_n, len(vc))} Categories in {x_col}"
            default_y = "Count"
        return _apply_plotly_style(fig, title or default_title, x_label or x_col, y_label or default_y)

    if chart_type == "Pie Chart":
        if y_col and effective_types.get(y_col) == "numerical":
            tmp = plot_df[[x_col, y_col]].copy()
            tmp[y_col] = pd.to_numeric(tmp[y_col], errors="coerce")
            tmp = tmp.dropna()
            tmp[x_col] = tmp[x_col].astype(str)
            pie_df = tmp.groupby(x_col, observed=True)[y_col].sum().sort_values(ascending=False)
        else:
            pie_df = plot_df[x_col].dropna().astype(str).value_counts()

        if len(pie_df) > top_n:
            head = pie_df.head(top_n)
            other_sum = pie_df.iloc[top_n:].sum()
            pie_df = pd.concat([head, pd.Series({"Other": other_sum})])

        df_pie = pie_df.reset_index()
        df_pie.columns = [x_col, "Value"]
        fig = px.pie(
            df_pie,
            names=x_col,
            values="Value",
            hole=0.38,
            color_discrete_sequence=colors,
        )
        fig.update_traces(textposition="inside", textinfo="percent+label")
        return _apply_plotly_style(fig, title or f"Composition of {x_col}", "", "")

    if chart_type == "Box Plot":
        if y_col:
            plot_df[y_col] = pd.to_numeric(plot_df[y_col], errors="coerce")
            plot_df = plot_df.dropna(subset=[y_col])
            # Limit categories if too many
            if plot_df[x_col].nunique() > top_n:
                keep = plot_df[x_col].astype(str).value_counts().head(top_n).index
                plot_df = plot_df[plot_df[x_col].astype(str).isin(keep)]
            fig = px.box(
                plot_df,
                x=x_col,
                y=y_col,
                color=color_col if color_col and color_col in plot_df.columns else x_col,
                color_discrete_sequence=colors,
                points="outliers",
            )
            return _apply_plotly_style(fig, title or f"{y_col} Distribution by {x_col}", x_label or x_col, y_label or y_col)
        plot_df[x_col] = pd.to_numeric(plot_df[x_col], errors="coerce")
        plot_df = plot_df.dropna(subset=[x_col])
        fig = px.box(
            plot_df,
            y=x_col,
            color_discrete_sequence=colors,
            points="outliers",
        )
        return _apply_plotly_style(fig, title or f"Box Plot of {x_col}", "", y_label or x_col)

    if chart_type == "Scatter Plot":
        plot_df[x_col] = pd.to_numeric(plot_df[x_col], errors="coerce")
        plot_df[y_col] = pd.to_numeric(plot_df[y_col], errors="coerce")
        plot_df = plot_df.dropna(subset=[x_col, y_col])
        # Sample large datasets gracefully for crisp browser interactivity
        if len(plot_df) > 5000:
            plot_df = plot_df.sample(5000, random_state=42)
        fig = px.scatter(
            plot_df,
            x=x_col,
            y=y_col,
            color=color_col if color_col and color_col in plot_df.columns else None,
            color_discrete_sequence=colors,
            opacity=0.72,
        )
        if show_trendline and len(plot_df) >= 3 and plot_df[x_col].nunique() > 1:
            coeffs = np.polyfit(plot_df[x_col], plot_df[y_col], 1)
            xs = np.linspace(plot_df[x_col].min(), plot_df[x_col].max(), 100)
            ys = coeffs[0] * xs + coeffs[1]
            fig.add_trace(
                go.Scatter(
                    x=xs,
                    y=ys,
                    mode="lines",
                    name="Trendline",
                    line=dict(color="#DC2626", width=2, dash="dash"),
                )
            )
        return _apply_plotly_style(fig, title or f"{y_col} vs {x_col}", x_label or x_col, y_label or y_col)

    if chart_type == "Line Chart":
        tmp = plot_df.copy()
        tmp[y_col] = pd.to_numeric(tmp[y_col], errors="coerce")
        if effective_types.get(x_col) == "datetime":
            tmp[x_col] = pd.to_datetime(tmp[x_col], errors="coerce")
            tmp = tmp.dropna(subset=[x_col, y_col])
            tmp["_period"] = tmp[x_col].dt.to_period("D").dt.to_timestamp()
            grp_keys = ["_period"] + ([color_col] if color_col and color_col != x_col else [])
            agg_df = getattr(tmp.groupby(grp_keys, observed=True)[y_col], agg_func)().reset_index()
            agg_df = agg_df.rename(columns={"_period": x_col}).sort_values(x_col)
        else:
            tmp = tmp.dropna(subset=[x_col, y_col])
            grp_keys = [x_col] + ([color_col] if color_col and color_col != x_col else [])
            agg_df = getattr(tmp.groupby(grp_keys, observed=True)[y_col], agg_func)().reset_index().sort_values(x_col)
        fig = px.line(
            agg_df,
            x=x_col,
            y=y_col,
            color=color_col if color_col and color_col != x_col else None,
            markers=len(agg_df) <= 60,
            color_discrete_sequence=colors,
        )
        return _apply_plotly_style(fig, title or f"{agg_func.title()} {y_col} over {x_col}", x_label or x_col, y_label or f"{agg_func.title()} ({y_col})")

    if chart_type == "Correlation Heatmap":
        corr = compute_correlation_matrix(plot_df, columns=corr_cols, method=corr_method)
        if corr.empty:
            raise ValueError("Not enough non-constant numerical columns to compute a correlation matrix.")
        fig = px.imshow(
            corr,
            text_auto=".2f",
            aspect="auto",
            zmin=-1,
            zmax=1,
            color_continuous_scale="RdBu_r",
        )
        return _apply_plotly_style(
            fig,
            title or f"{corr_method.title()} Correlation Heatmap",
            "",
            "",
            height=max(420, min(680, 48 * len(corr.columns) + 120)),
        )

    raise ValueError(f"Unsupported chart type: {chart_type}")


def build_quality_gauge(score: float) -> go.Figure:
    """Build a crisp Plotly gauge chart for the overall Dataset Quality Score."""
    if score >= 90:
        bar_color = "#16A34A"
    elif score >= 75:
        bar_color = "#0D9488"
    elif score >= 60:
        bar_color = "#D97706"
    else:
        bar_color = "#DC2626"

    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=score,
            number={"suffix": "/100", "font": {"size": 30, "color": "#0F172A"}},
            title={"text": "Quality Score", "font": {"size": 14, "color": "#475569"}},
            gauge={
                "axis": {"range": [0, 100], "tickcolor": "#94A3B8"},
                "bar": {"color": bar_color, "thickness": 0.28},
                "bgcolor": "#F1F5F9",
                "borderwidth": 0,
                "steps": [
                    {"range": [0, 60], "color": "#FEE2E2"},
                    {"range": [60, 75], "color": "#FEF3C7"},
                    {"range": [75, 90], "color": "#CCFBF1"},
                    {"range": [90, 100], "color": "#DCFCE7"},
                ],
            },
        )
    )
    fig.update_layout(
        height=240,
        margin=dict(l=20, r=20, t=35, b=10),
        paper_bgcolor="#FFFFFF",
    )
    return fig


def build_type_breakdown_chart(summary: Dict[str, Any]) -> go.Figure:
    """Donut chart summarizing column semantic types."""
    labels = ["Numerical", "Categorical", "Datetime", "Boolean"]
    values = [
        summary.get("numerical_cols", 0),
        summary.get("categorical_cols", 0),
        summary.get("datetime_cols", 0),
        summary.get("boolean_cols", 0),
    ]
    filtered = [(l, v) for l, v in zip(labels, values) if v > 0]
    if not filtered:
        filtered = [("No Columns", 1)]
    df_t = pd.DataFrame(filtered, columns=["Type", "Count"])
    fig = px.pie(
        df_t,
        names="Type",
        values="Count",
        hole=0.52,
        color="Type",
        color_discrete_map={
            "Numerical": "#2563EB",
            "Categorical": "#0D9488",
            "Datetime": "#7C3AED",
            "Boolean": "#D97706",
        },
    )
    fig.update_traces(textinfo="value+percent", textposition="inside")
    return _apply_plotly_style(fig, "Column Types Distribution", "", "", height=260)


def build_missing_values_chart(missing_table: pd.DataFrame, max_cols: int = 12) -> Optional[go.Figure]:
    """Horizontal bar chart of top columns with missing values."""
    if missing_table is None or missing_table.empty:
        return None
    has_missing = missing_table[missing_table["Missing Count"] > 0].head(max_cols)
    if has_missing.empty:
        return None
    has_missing = has_missing.sort_values("Missing %", ascending=True)
    fig = px.bar(
        has_missing,
        x="Missing %",
        y="Column",
        orientation="h",
        text=has_missing["Missing %"].apply(lambda v: f"{v:.1f}%"),
        color="Missing %",
        color_continuous_scale=["#60A5FA", "#D97706", "#DC2626"],
    )
    fig.update_coloraxes(showscale=False)
    fig.update_traces(textposition="outside")
    return _apply_plotly_style(fig, "Missing Values by Column (%)", "Missing Percentage (%)", "", height=max(260, len(has_missing) * 28 + 100))


# ---------------------------------------------------------------------------
# High-DPI Static Matplotlib/Seaborn Renderers (guaranteed PNG & PDF output)
# ---------------------------------------------------------------------------

def render_static_chart_png(
    df: pd.DataFrame,
    chart_type: str,
    effective_types: Dict[str, str],
    x_col: Optional[str] = None,
    y_col: Optional[str] = None,
    agg_func: str = "mean",
    top_n: int = 12,
    nbins: int = 25,
    title: Optional[str] = None,
    corr_method: str = "pearson",
    corr_cols: Optional[List[str]] = None,
    dpi: int = 160,
) -> bytes:
    """Render any supported chart to crisp PNG bytes using Matplotlib/Seaborn."""
    sns.set_theme(style="whitegrid", context="notebook")
    fig, ax = plt.subplots(figsize=(7.6, 4.3), dpi=dpi)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")

    primary = "#2563EB"
    palette = ["#2563EB", "#0D9488", "#7C3AED", "#D97706", "#DC2626", "#059669", "#0891B2", "#64748B"]

    try:
        if chart_type == "Histogram" and x_col:
            vals = pd.to_numeric(df[x_col], errors="coerce").dropna()
            ax.hist(vals, bins=nbins, color=primary, edgecolor="#FFFFFF", alpha=0.88)
            ax.set_title(title or f"Distribution of {x_col}", fontsize=12, fontweight="bold", color="#0F172A")
            ax.set_xlabel(x_col)
            ax.set_ylabel("Count")

        elif chart_type == "Bar Chart" and x_col:
            if y_col:
                tmp = df[[x_col, y_col]].copy()
                tmp[y_col] = pd.to_numeric(tmp[y_col], errors="coerce")
                tmp = tmp.dropna()
                agg = getattr(tmp.groupby(x_col, observed=True)[y_col], agg_func)().sort_values(ascending=False).head(top_n)
                ax.bar(agg.index.astype(str), agg.values, color=primary, alpha=0.9)
                ax.set_ylabel(f"{agg_func.title()} ({y_col})")
                ax.set_title(title or f"{agg_func.title()} of {y_col} by {x_col}", fontsize=12, fontweight="bold", color="#0F172A")
            else:
                vc = df[x_col].dropna().astype(str).value_counts().head(top_n)
                ax.bar(vc.index, vc.values, color="#0D9488", alpha=0.9)
                ax.set_ylabel("Count")
                ax.set_title(title or f"Top Categories in {x_col}", fontsize=12, fontweight="bold", color="#0F172A")
            plt.xticks(rotation=30, ha="right", fontsize=8.5)

        elif chart_type == "Pie Chart" and x_col:
            vc = df[x_col].dropna().astype(str).value_counts()
            if len(vc) > 8:
                head = vc.head(7)
                vc = pd.concat([head, pd.Series({"Other": vc.iloc[7:].sum()})])
            ax.pie(vc.values, labels=vc.index, autopct="%1.1f%%", colors=palette[: len(vc)], startangle=90, textprops={"fontsize": 8.5})
            ax.set_title(title or f"Composition of {x_col}", fontsize=12, fontweight="bold", color="#0F172A")

        elif chart_type == "Box Plot":
            if y_col and x_col:
                tmp = df[[x_col, y_col]].copy()
                tmp[y_col] = pd.to_numeric(tmp[y_col], errors="coerce")
                tmp = tmp.dropna()
                keep = tmp[x_col].astype(str).value_counts().head(8).index
                tmp = tmp[tmp[x_col].astype(str).isin(keep)]
                sns.boxplot(data=tmp, x=x_col, y=y_col, hue=x_col, legend=False, palette="Blues_d", ax=ax)
                ax.set_title(title or f"{y_col} by {x_col}", fontsize=12, fontweight="bold", color="#0F172A")
                plt.xticks(rotation=25, ha="right", fontsize=8.5)
            elif x_col:
                vals = pd.to_numeric(df[x_col], errors="coerce").dropna()
                sns.boxplot(y=vals, color=primary, ax=ax)
                ax.set_title(title or f"Box Plot of {x_col}", fontsize=12, fontweight="bold", color="#0F172A")

        elif chart_type == "Scatter Plot" and x_col and y_col:
            tmp = df[[x_col, y_col]].apply(pd.to_numeric, errors="coerce").dropna()
            if len(tmp) > 3000:
                tmp = tmp.sample(3000, random_state=42)
            ax.scatter(tmp[x_col], tmp[y_col], color=primary, alpha=0.6, s=22, edgecolors="none")
            ax.set_xlabel(x_col)
            ax.set_ylabel(y_col)
            ax.set_title(title or f"{y_col} vs {x_col}", fontsize=12, fontweight="bold", color="#0F172A")

        elif chart_type == "Line Chart" and x_col and y_col:
            tmp = df[[x_col, y_col]].copy()
            tmp[y_col] = pd.to_numeric(tmp[y_col], errors="coerce")
            if effective_types.get(x_col) == "datetime":
                tmp[x_col] = pd.to_datetime(tmp[x_col], errors="coerce")
            tmp = tmp.dropna()
            grouped = getattr(tmp.groupby(x_col, observed=True)[y_col], agg_func)().sort_index()
            ax.plot(grouped.index, grouped.values, color=primary, linewidth=2.0)
            ax.set_xlabel(x_col)
            ax.set_ylabel(f"{agg_func.title()} ({y_col})")
            ax.set_title(title or f"{agg_func.title()} {y_col} over {x_col}", fontsize=12, fontweight="bold", color="#0F172A")
            plt.xticks(rotation=25, ha="right", fontsize=8)

        elif chart_type == "Correlation Heatmap":
            corr = compute_correlation_matrix(df, columns=corr_cols, method=corr_method)
            if corr.empty:
                ax.text(0.5, 0.5, "Insufficient numerical columns for correlation heatmap.", ha="center", va="center")
                ax.axis("off")
            else:
                sns.heatmap(
                    corr,
                    annot=len(corr.columns) <= 10,
                    fmt=".2f",
                    cmap="RdBu_r",
                    vmin=-1,
                    vmax=1,
                    center=0,
                    square=False,
                    linewidths=0.4,
                    cbar_kws={"shrink": 0.85},
                    ax=ax,
                )
                ax.set_title(title or f"{corr_method.title()} Correlation Heatmap", fontsize=12, fontweight="bold", color="#0F172A")
                plt.xticks(rotation=35, ha="right", fontsize=8)
                plt.yticks(rotation=0, fontsize=8)

        fig.tight_layout()
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight", facecolor="#FFFFFF")
        buf.seek(0)
        return buf.getvalue()
    finally:
        plt.close(fig)


def render_missing_bar_png(missing_table: pd.DataFrame, max_cols: int = 10, dpi: int = 150) -> Optional[bytes]:
    """Render a clean horizontal bar chart of missing value percentages for PDF embedding."""
    if missing_table is None or missing_table.empty:
        return None
    sub = missing_table[missing_table["Missing Count"] > 0].head(max_cols)
    if sub.empty:
        return None
    sub = sub.sort_values("Missing %", ascending=True)
    fig, ax = plt.subplots(figsize=(7.2, max(2.8, len(sub) * 0.42)), dpi=dpi)
    fig.patch.set_facecolor("#FFFFFF")
    colors = ["#DC2626" if p >= 30 else "#D97706" if p >= 10 else "#2563EB" for p in sub["Missing %"]]
    bars = ax.barh(sub["Column"], sub["Missing %"], color=colors, alpha=0.9)
    for bar, val in zip(bars, sub["Missing %"]):
        ax.text(val + 0.5, bar.get_y() + bar.get_height() / 2, f"{val:.1f}%", va="center", fontsize=8.5, color="#0F172A")
    ax.set_xlabel("Missing Values (%)")
    ax.set_title("Missing Values by Column", fontsize=11.5, fontweight="bold", color="#0F172A")
    ax.set_xlim(0, max(sub["Missing %"].max() * 1.18, 5))
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight", facecolor="#FFFFFF")
    buf.seek(0)
    plt.close(fig)
    return buf.getvalue()


def render_quality_subscores_png(subscores: Dict[str, float], dpi: int = 150) -> bytes:
    """Render horizontal bar chart of data quality subscores for PDF embedding."""
    labels = list(subscores.keys())[::-1]
    values = [subscores[k] for k in labels]
    colors = ["#16A34A" if v >= 90 else "#0D9488" if v >= 75 else "#D97706" if v >= 60 else "#DC2626" for v in values]
    fig, ax = plt.subplots(figsize=(7.2, 3.0), dpi=dpi)
    fig.patch.set_facecolor("#FFFFFF")
    bars = ax.barh(labels, values, color=colors, alpha=0.92, height=0.58)
    for bar, val in zip(bars, values):
        ax.text(min(val + 1.5, 102), bar.get_y() + bar.get_height() / 2, f"{val:.1f}", va="center", fontsize=9, fontweight="bold", color="#0F172A")
    ax.set_xlim(0, 110)
    ax.set_title("Data Quality Dimension Scores (0–100)", fontsize=11.5, fontweight="bold", color="#0F172A")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight", facecolor="#FFFFFF")
    buf.seek(0)
    plt.close(fig)
    return buf.getvalue()
