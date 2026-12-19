"""Automated and configurable Exploratory Data Analysis (EDA) engine."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats as scipy_stats


def compute_numerical_summary(
    df: pd.DataFrame,
    columns: Optional[List[str]] = None,
    percentiles: Optional[List[float]] = None,
) -> pd.DataFrame:
    """Compute comprehensive descriptive statistics for numerical columns."""
    if columns is None:
        target_cols = [
            c for c in df.columns
            if pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c])
        ]
    else:
        target_cols = [c for c in columns if c in df.columns]

    if not target_cols:
        return pd.DataFrame()

    pcts = percentiles or [0.05, 0.25, 0.50, 0.75, 0.95]
    rows = []

    for col in target_cols:
        s = pd.to_numeric(df[col], errors="coerce").dropna()
        if s.empty:
            continue
        modes = s.mode()
        mode_val = float(modes.iloc[0]) if not modes.empty else np.nan
        q1 = float(s.quantile(0.25))
        q3 = float(s.quantile(0.75))
        row: Dict[str, Any] = {
            "Column": col,
            "Count": int(s.count()),
            "Missing": int(df[col].isna().sum()),
            "Mean": round(float(s.mean()), 4),
            "Median": round(float(s.median()), 4),
            "Mode": round(mode_val, 4) if pd.notna(mode_val) else None,
            "Std Dev": round(float(s.std(ddof=1)), 4) if len(s) > 1 else 0.0,
            "Variance": round(float(s.var(ddof=1)), 4) if len(s) > 1 else 0.0,
            "Min": round(float(s.min()), 4),
            "Q1 (25%)": round(q1, 4),
            "Q3 (75%)": round(q3, 4),
            "IQR": round(q3 - q1, 4),
            "Max": round(float(s.max()), 4),
            "Skewness": round(float(s.skew()), 4) if len(s) > 2 else 0.0,
            "Kurtosis": round(float(s.kurt()), 4) if len(s) > 3 else 0.0,
        }
        for p in pcts:
            label = f"P{int(round(p * 100))}"
            if label not in row and p not in (0.25, 0.75):
                row[label] = round(float(s.quantile(p)), 4)
        rows.append(row)

    return pd.DataFrame(rows)


def compute_categorical_summary(
    df: pd.DataFrame,
    columns: Optional[List[str]] = None,
) -> pd.DataFrame:
    """Compute descriptive summary metrics for categorical/boolean columns."""
    if columns is None:
        target_cols = [
            c for c in df.columns
            if not (pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c]))
            and not pd.api.types.is_datetime64_any_dtype(df[c])
        ]
    else:
        target_cols = [c for c in columns if c in df.columns]

    rows = []
    total_rows = len(df)
    for col in target_cols:
        s = df[col].dropna()
        if s.empty:
            rows.append(
                {
                    "Column": col,
                    "Count": 0,
                    "Missing": total_rows,
                    "Unique": 0,
                    "Top Value": "N/A",
                    "Top Freq": 0,
                    "Top %": 0.0,
                }
            )
            continue
        vc = s.astype(str).value_counts()
        top_val = str(vc.index[0])
        top_freq = int(vc.iloc[0])
        top_pct = (top_freq / len(s) * 100.0) if len(s) else 0.0
        rows.append(
            {
                "Column": col,
                "Count": int(len(s)),
                "Missing": int(df[col].isna().sum()),
                "Unique": int(s.nunique()),
                "Top Value": top_val if len(top_val) <= 40 else top_val[:37] + "...",
                "Top Freq": top_freq,
                "Top %": round(top_pct, 2),
            }
        )
    return pd.DataFrame(rows)


def compute_frequency_distribution(
    df: pd.DataFrame,
    column: str,
    top_n: int = 20,
    include_missing: bool = False,
) -> pd.DataFrame:
    """Compute value counts, relative percentage, and cumulative percentage for a column."""
    if column not in df.columns:
        return pd.DataFrame()
    s = df[column].copy()
    if include_missing:
        s = s.astype(object).where(s.notna(), "<Missing>")
    else:
        s = s.dropna()
    if s.empty:
        return pd.DataFrame(columns=["Value", "Count", "Percentage %", "Cumulative %"])

    vc = s.astype(str).value_counts().head(top_n)
    total = float(len(s))
    pcts = (vc.values / total * 100.0)
    cum_pcts = np.cumsum(pcts)
    return pd.DataFrame(
        {
            "Value": vc.index.tolist(),
            "Count": vc.values.astype(int).tolist(),
            "Percentage %": np.round(pcts, 2).tolist(),
            "Cumulative %": np.round(cum_pcts, 2).tolist(),
        }
    )


def compute_groupby_aggregation(
    df: pd.DataFrame,
    group_cols: List[str],
    target_col: str,
    agg_funcs: List[str],
) -> pd.DataFrame:
    """Execute a safe group-by operation with multiple aggregation functions."""
    valid_groups = [c for c in group_cols if c in df.columns]
    if not valid_groups:
        raise ValueError("Please select at least one grouping column.")
    if target_col not in df.columns:
        raise ValueError("Please select a valid target column.")
    if not agg_funcs:
        raise ValueError("Please select at least one aggregation function.")

    supported_map = {
        "count": "count",
        "sum": "sum",
        "mean": "mean",
        "median": "median",
        "min": "min",
        "max": "max",
        "std": "std",
        "var": "var",
        "nunique": "nunique",
    }
    numeric_only = {"sum", "mean", "median", "std", "var"}
    is_num = pd.api.types.is_numeric_dtype(df[target_col]) and not pd.api.types.is_bool_dtype(df[target_col])

    chosen = [supported_map[f] for f in agg_funcs if f in supported_map]
    if not is_num:
        chosen = [f for f in chosen if f not in numeric_only]
        if not chosen:
            raise ValueError(
                f"Column '{target_col}' is non-numeric. Use 'count' or 'nunique' aggregations."
            )

    grouped = df.groupby(valid_groups, dropna=False, observed=True)[target_col].agg(chosen)
    if isinstance(grouped, pd.Series):
        grouped = grouped.to_frame(name=f"{target_col}_{chosen[0]}")
    else:
        grouped.columns = [f"{col}" for col in grouped.columns]

    grouped = grouped.reset_index()
    for c in grouped.columns:
        if pd.api.types.is_float_dtype(grouped[c]):
            grouped[c] = grouped[c].round(4)
    return grouped


def compute_correlation_matrix(
    df: pd.DataFrame,
    columns: Optional[List[str]] = None,
    method: str = "pearson",
) -> pd.DataFrame:
    """Compute a correlation matrix for numerical columns."""
    if method not in ("pearson", "spearman", "kendall"):
        method = "pearson"

    if columns is None:
        num_cols = [
            c for c in df.columns
            if pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c])
        ]
    else:
        num_cols = [
            c for c in columns
            if c in df.columns
            and pd.api.types.is_numeric_dtype(df[c])
            and not pd.api.types.is_bool_dtype(df[c])
        ]

    if len(num_cols) < 2:
        return pd.DataFrame()

    num_df = df[num_cols].apply(pd.to_numeric, errors="coerce")
    # Drop constant columns (zero variance produces all NaN correlations)
    non_constant = [c for c in num_df.columns if num_df[c].nunique(dropna=True) > 1]
    if len(non_constant) < 2:
        return pd.DataFrame()

    corr = num_df[non_constant].corr(method=method)
    return corr.round(4)


def get_top_correlations(corr_matrix: pd.DataFrame, top_n: int = 10) -> pd.DataFrame:
    """Extract the strongest unique variable pairs from a correlation matrix."""
    if corr_matrix is None or corr_matrix.empty or corr_matrix.shape[0] < 2:
        return pd.DataFrame(columns=["Feature A", "Feature B", "Correlation", "Strength"])

    pairs = []
    cols = list(corr_matrix.columns)
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            val = corr_matrix.iloc[i, j]
            if pd.isna(val):
                continue
            abs_val = abs(float(val))
            if abs_val >= 0.7:
                strength = "Strong"
            elif abs_val >= 0.4:
                strength = "Moderate"
            elif abs_val >= 0.2:
                strength = "Weak"
            else:
                strength = "Negligible"
            direction = "Positive" if val >= 0 else "Negative"
            pairs.append(
                {
                    "Feature A": cols[i],
                    "Feature B": cols[j],
                    "Correlation": round(float(val), 4),
                    "Abs Corr": round(abs_val, 4),
                    "Strength": f"{strength} ({direction})",
                }
            )

    if not pairs:
        return pd.DataFrame(columns=["Feature A", "Feature B", "Correlation", "Strength"])
    out = pd.DataFrame(pairs).sort_values("Abs Corr", ascending=False).head(top_n)
    return out.drop(columns=["Abs Corr"]).reset_index(drop=True)


def analyze_relationship(
    df: pd.DataFrame,
    col_a: str,
    col_b: str,
    type_a: str,
    type_b: str,
) -> Dict[str, Any]:
    """Automatically select and run an appropriate bivariate statistical test."""
    if col_a not in df.columns or col_b not in df.columns:
        return {"method": "Invalid", "summary": "Selected columns not found.", "table": pd.DataFrame()}

    sub = df[[col_a, col_b]].dropna()
    if len(sub) < 3:
        return {"method": "Insufficient Data", "summary": "At least 3 non-null paired rows are required.", "table": pd.DataFrame()}

    # Numerical vs Numerical -> Pearson & Spearman
    if type_a == "numerical" and type_b == "numerical":
        x = pd.to_numeric(sub[col_a], errors="coerce")
        y = pd.to_numeric(sub[col_b], errors="coerce")
        valid = pd.concat([x, y], axis=1).dropna()
        if len(valid) < 3 or valid.iloc[:, 0].nunique() < 2 or valid.iloc[:, 1].nunique() < 2:
            return {"method": "Correlation", "summary": "Insufficient variance to compute correlation.", "table": pd.DataFrame()}
        r_p, p_p = scipy_stats.pearsonr(valid.iloc[:, 0], valid.iloc[:, 1])
        r_s, p_s = scipy_stats.spearmanr(valid.iloc[:, 0], valid.iloc[:, 1])
        table = pd.DataFrame(
            [
                {"Test": "Pearson r", "Statistic": round(float(r_p), 4), "p-value": round(float(p_p), 6), "Significant (α=0.05)": "Yes" if p_p < 0.05 else "No"},
                {"Test": "Spearman ρ", "Statistic": round(float(r_s), 4), "p-value": round(float(p_s), 6), "Significant (α=0.05)": "Yes" if p_s < 0.05 else "No"},
            ]
        )
        return {
            "method": "Correlation Analysis (Numerical × Numerical)",
            "summary": f"Pearson r = {r_p:.3f} (p={p_p:.4g}); Spearman ρ = {r_s:.3f} (p={p_s:.4g}) across {len(valid):,} observations.",
            "table": table,
        }

    # Categorical/Boolean vs Categorical/Boolean -> Chi-square test
    if type_a in ("categorical", "boolean") and type_b in ("categorical", "boolean"):
        ct = pd.crosstab(sub[col_a].astype(str), sub[col_b].astype(str))
        if ct.shape[0] < 2 or ct.shape[1] < 2:
            return {"method": "Cross-Tabulation", "summary": "Need at least 2 categories in each column for Chi-square test.", "table": ct.reset_index()}
        chi2, p_val, dof, _ = scipy_stats.chi2_contingency(ct)
        n = ct.sum().sum()
        min_dim = min(ct.shape) - 1
        cramers_v = float(np.sqrt(chi2 / (n * min_dim))) if (n > 0 and min_dim > 0) else 0.0
        # Limit displayed crosstab size for readability
        display_ct = ct.iloc[:15, :12].reset_index()
        return {
            "method": "Chi-Square Test of Independence (Categorical × Categorical)",
            "summary": f"χ² = {chi2:.3f}, dof = {dof}, p-value = {p_val:.4g}, Cramér's V = {cramers_v:.3f}. "
                       f"{'Statistically significant association.' if p_val < 0.05 else 'No statistically significant association at α=0.05.'}",
            "table": display_ct,
        }

    # Numerical vs Categorical/Boolean -> Group summary + ANOVA / Kruskal
    if (type_a == "numerical" and type_b in ("categorical", "boolean")) or (
        type_b == "numerical" and type_a in ("categorical", "boolean")
    ):
        num_col, cat_col = (col_a, col_b) if type_a == "numerical" else (col_b, col_a)
        tmp = sub.copy()
        tmp[num_col] = pd.to_numeric(tmp[num_col], errors="coerce")
        tmp = tmp.dropna()
        grouped_table = (
            tmp.groupby(cat_col, observed=True)[num_col]
            .agg(["count", "mean", "median", "std", "min", "max"])
            .round(3)
            .sort_values("count", ascending=False)
            .head(20)
            .reset_index()
        )
        groups = [g[num_col].values for _, g in tmp.groupby(cat_col, observed=True) if len(g) >= 2]
        if len(groups) >= 2:
            stat, p_val = scipy_stats.kruskal(*groups)
            sig_msg = "Statistically significant difference across groups." if p_val < 0.05 else "No statistically significant difference at α=0.05."
            summary = f"Kruskal-Wallis H = {stat:.3f}, p-value = {p_val:.4g} across {len(groups)} groups. {sig_msg}"
        else:
            summary = f"Summary of '{num_col}' grouped by '{cat_col}'."
        return {
            "method": "Group Comparison (Numerical × Categorical)",
            "summary": summary,
            "table": grouped_table,
        }

    # Fallback involving datetime
    dt_col, other_col = (col_a, col_b) if type_a == "datetime" else (col_b, col_a)
    dt_s = pd.to_datetime(sub[dt_col], errors="coerce")
    if pd.api.types.is_numeric_dtype(sub[other_col]):
        trend = (
            pd.DataFrame({"Period": dt_s.dt.to_period("M").astype(str), other_col: pd.to_numeric(sub[other_col], errors="coerce")})
            .dropna()
            .groupby("Period")[other_col]
            .agg(["count", "mean", "sum", "min", "max"])
            .round(3)
            .reset_index()
        )
        return {
            "method": "Temporal Trend Summary (Datetime × Numerical)",
            "summary": f"Monthly aggregation of '{other_col}' over '{dt_col}'.",
            "table": trend.head(36),
        }
    return {
        "method": "Temporal Frequency Summary",
        "summary": f"Record counts over time grouped by '{other_col}'.",
        "table": sub.head(20).reset_index(drop=True),
    }
