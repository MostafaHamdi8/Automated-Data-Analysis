"""Automated Data Quality Assessment & Recommendation Engine."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from modules.data_loader import detect_column_types
from modules.utils import dataframe_memory_bytes, get_effective_types, group_columns_by_type


def detect_outliers_iqr(series: pd.Series, factor: float = 1.5) -> Dict[str, Any]:
    """Detect outliers in a numeric Series using the Interquartile Range (IQR) method."""
    numeric = pd.to_numeric(series, errors="coerce").dropna()
    if len(numeric) < 4:
        return {
            "count": 0,
            "percentage": 0.0,
            "q1": None,
            "q3": None,
            "iqr": None,
            "lower_bound": None,
            "upper_bound": None,
            "min": float(numeric.min()) if not numeric.empty else None,
            "max": float(numeric.max()) if not numeric.empty else None,
        }

    q1 = float(numeric.quantile(0.25))
    q3 = float(numeric.quantile(0.75))
    iqr = q3 - q1
    lower = q1 - factor * iqr
    upper = q3 + factor * iqr
    if iqr == 0:
        mask = pd.Series(False, index=numeric.index)
    else:
        mask = (numeric < lower) | (numeric > upper)
    outlier_count = int(mask.sum())
    pct = (outlier_count / len(numeric) * 100.0) if len(numeric) else 0.0
    return {
        "count": outlier_count,
        "percentage": round(pct, 2),
        "q1": round(q1, 4),
        "q3": round(q3, 4),
        "iqr": round(iqr, 4),
        "lower_bound": round(lower, 4),
        "upper_bound": round(upper, 4),
        "min": round(float(numeric.min()), 4),
        "max": round(float(numeric.max()), 4),
    }


def assess_data_quality(
    df: pd.DataFrame,
    effective_types: Optional[Dict[str, str]] = None,
    type_issues: Optional[List[Dict[str, str]]] = None,
) -> Dict[str, Any]:
    """
    Generate a comprehensive automated data quality assessment including:
    - Completeness / missing values breakdown
    - Duplicate records analysis
    - IQR outlier analysis across numerical columns
    - Constant and high-cardinality columns
    - Data type consistency issues
    - Unique values profile
    - Weighted overall quality score (0–100)
    - Actionable, human-readable recommendations
    """
    if df is None or df.empty:
        return {
            "score": 0.0,
            "grade": "Empty",
            "subscores": {},
            "summary": {},
            "missing_table": pd.DataFrame(),
            "outlier_table": pd.DataFrame(),
            "uniqueness_table": pd.DataFrame(),
            "constant_columns": [],
            "high_cardinality_columns": [],
            "all_null_columns": [],
            "type_issues": [],
            "issues": [{"severity": "high", "category": "Dataset", "message": "Dataset is empty."}],
            "recommendations": ["Upload a non-empty CSV or Excel dataset to begin analysis."],
        }

    detected_types, detected_issues = detect_column_types(df)
    eff_types = effective_types or get_effective_types(df, detected_types)
    t_issues = type_issues if type_issues is not None else detected_issues
    grouped = group_columns_by_type(eff_types)

    total_rows, total_cols = df.shape
    total_cells = total_rows * total_cols

    # 1. Missing values analysis
    missing_counts = df.isna().sum()
    total_missing = int(missing_counts.sum())
    missing_pct_total = (total_missing / total_cells * 100.0) if total_cells else 0.0

    missing_rows = []
    for col in df.columns:
        cnt = int(missing_counts[col])
        pct = (cnt / total_rows * 100.0) if total_rows else 0.0
        missing_rows.append(
            {
                "Column": col,
                "Type": eff_types.get(col, "categorical").title(),
                "Missing Count": cnt,
                "Missing %": round(pct, 2),
                "Non-Null Count": int(total_rows - cnt),
            }
        )
    missing_table = pd.DataFrame(missing_rows).sort_values(
        by=["Missing Count", "Column"], ascending=[False, True]
    ).reset_index(drop=True)
    all_null_columns = [r["Column"] for r in missing_rows if r["Missing Count"] == total_rows]

    # 2. Duplicate analysis
    dup_count = int(df.duplicated().sum())
    dup_pct = (dup_count / total_rows * 100.0) if total_rows else 0.0

    # 3. Outlier analysis (numerical columns)
    outlier_rows = []
    total_outlier_cells = 0
    total_numeric_non_null = 0
    for col in grouped["numerical"]:
        stats = detect_outliers_iqr(df[col])
        total_outlier_cells += stats["count"]
        total_numeric_non_null += int(pd.to_numeric(df[col], errors="coerce").notna().sum())
        outlier_rows.append(
            {
                "Column": col,
                "Outlier Count": stats["count"],
                "Outlier %": stats["percentage"],
                "Q1": stats["q1"],
                "Q3": stats["q3"],
                "IQR": stats["iqr"],
                "Lower Bound": stats["lower_bound"],
                "Upper Bound": stats["upper_bound"],
            }
        )
    outlier_table = (
        pd.DataFrame(outlier_rows).sort_values("Outlier Count", ascending=False).reset_index(drop=True)
        if outlier_rows
        else pd.DataFrame(columns=["Column", "Outlier Count", "Outlier %", "Q1", "Q3", "IQR", "Lower Bound", "Upper Bound"])
    )
    outlier_rate = (total_outlier_cells / total_numeric_non_null * 100.0) if total_numeric_non_null else 0.0

    # 4. Uniqueness & constant column detection
    uniqueness_rows = []
    constant_columns: List[str] = []
    high_cardinality_columns: List[str] = []
    for col in df.columns:
        non_null_n = int(df[col].notna().sum())
        n_unique = int(df[col].nunique(dropna=True))
        unique_ratio = (n_unique / non_null_n * 100.0) if non_null_n else 0.0
        is_constant = n_unique <= 1
        if is_constant and non_null_n > 0:
            constant_columns.append(col)
        if eff_types.get(col) == "categorical" and total_rows >= 20 and unique_ratio >= 90.0:
            high_cardinality_columns.append(col)
        uniqueness_rows.append(
            {
                "Column": col,
                "Type": eff_types.get(col, "categorical").title(),
                "Unique Values": n_unique,
                "Unique %": round(unique_ratio, 2),
                "Constant": "Yes" if is_constant else "No",
            }
        )
    uniqueness_table = pd.DataFrame(uniqueness_rows)

    # 5. Weighted quality subscores (0–100)
    completeness_score = max(0.0, 100.0 - missing_pct_total * 1.4)
    uniqueness_score = max(0.0, 100.0 - dup_pct * 2.5)
    consistency_score = max(0.0, 100.0 - (len(t_issues) / max(total_cols, 1)) * 45.0)
    outlier_score = max(0.0, 100.0 - min(outlier_rate * 2.0, 45.0))
    schema_penalty = (len(constant_columns) + len(all_null_columns)) / max(total_cols, 1) * 60.0
    schema_score = max(0.0, 100.0 - schema_penalty)

    overall_score = round(
        completeness_score * 0.35
        + uniqueness_score * 0.25
        + consistency_score * 0.15
        + outlier_score * 0.15
        + schema_score * 0.10,
        1,
    )
    overall_score = float(np.clip(overall_score, 0.0, 100.0))

    if overall_score >= 90:
        grade = "Excellent"
    elif overall_score >= 75:
        grade = "Good"
    elif overall_score >= 60:
        grade = "Fair"
    else:
        grade = "Needs Attention"

    # 6. Issues and recommendations
    issues: List[Dict[str, str]] = []
    recommendations: List[Dict[str, str]] = []

    cols_high_missing = missing_table[missing_table["Missing %"] >= 30.0]["Column"].tolist()
    cols_some_missing = missing_table[
        (missing_table["Missing Count"] > 0) & (missing_table["Missing %"] < 30.0)
    ]["Column"].tolist()

    if all_null_columns:
        issues.append(
            {
                "severity": "high",
                "category": "Missing Data",
                "message": f"{len(all_null_columns)} column(s) are completely empty: {', '.join(all_null_columns[:5])}.",
            }
        )
        recommendations.append(
            {
                "priority": "high",
                "text": f"Drop completely empty column(s) ({', '.join(all_null_columns[:5])}) in Data Cleaning.",
            }
        )

    if cols_high_missing:
        issues.append(
            {
                "severity": "high",
                "category": "Missing Data",
                "message": f"{len(cols_high_missing)} column(s) have ≥30% missing values: {', '.join(cols_high_missing[:5])}.",
            }
        )
        recommendations.append(
            {
                "priority": "high",
                "text": f"Review high-missingness column(s) ({', '.join(cols_high_missing[:5])}); consider dropping them or imputing with a domain-appropriate constant/median.",
            }
        )
    elif cols_some_missing:
        issues.append(
            {
                "severity": "medium",
                "category": "Missing Data",
                "message": f"{len(cols_some_missing)} column(s) contain missing values ({total_missing:,} missing cells, {missing_pct_total:.1f}% overall).",
            }
        )
        recommendations.append(
            {
                "priority": "medium",
                "text": "Impute missing numerical values with median/mean and categorical values with mode or a constant placeholder.",
            }
        )

    if dup_count > 0:
        sev = "high" if dup_pct >= 5.0 else "medium"
        issues.append(
            {
                "severity": sev,
                "category": "Duplicates",
                "message": f"{dup_count:,} duplicate row(s) detected ({dup_pct:.2f}% of dataset).",
            }
        )
        recommendations.append(
            {
                "priority": sev,
                "text": f"Remove the {dup_count:,} duplicate row(s) unless repeated observations are expected in your domain.",
            }
        )

    if total_outlier_cells > 0:
        outlier_cols = outlier_table[outlier_table["Outlier Count"] > 0]["Column"].tolist()
        sev = "medium" if outlier_rate >= 2.0 else "low"
        issues.append(
            {
                "severity": sev,
                "category": "Outliers",
                "message": f"{total_outlier_cells:,} IQR outlier value(s) detected across {len(outlier_cols)} numerical column(s).",
            }
        )
        recommendations.append(
            {
                "priority": sev,
                "text": f"Inspect outliers in {', '.join(outlier_cols[:5])}. Choose capping (winsorization) to preserve sample size or removal if they represent data-entry errors.",
            }
        )

    if constant_columns:
        issues.append(
            {
                "severity": "medium",
                "category": "Schema",
                "message": f"{len(constant_columns)} constant column(s) carry no variance: {', '.join(constant_columns[:5])}.",
            }
        )
        recommendations.append(
            {
                "priority": "medium",
                "text": f"Consider removing constant column(s) ({', '.join(constant_columns[:5])}) prior to modeling or visualization.",
            }
        )

    if t_issues:
        sample_cols = ", ".join(item["column"] for item in t_issues[:5])
        issues.append(
            {
                "severity": "medium",
                "category": "Type Consistency",
                "message": f"{len(t_issues)} column(s) may be stored with suboptimal dtypes: {sample_cols}.",
            }
        )
        recommendations.append(
            {
                "priority": "medium",
                "text": f"Review and convert column types for {sample_cols} in Data Explorer or Data Cleaning.",
            }
        )

    if high_cardinality_columns:
        issues.append(
            {
                "severity": "low",
                "category": "Cardinality",
                "message": f"{len(high_cardinality_columns)} categorical column(s) appear identifier-like (≥90% unique): {', '.join(high_cardinality_columns[:5])}.",
            }
        )
        recommendations.append(
            {
                "priority": "low",
                "text": f"Avoid One-Hot Encoding high-cardinality identifier column(s) ({', '.join(high_cardinality_columns[:5])}) to prevent feature explosion.",
            }
        )

    if not recommendations:
        recommendations.append(
            {
                "priority": "low",
                "text": "Dataset quality is strong with no major anomalies detected. Proceed directly to EDA, visualization, or modeling.",
            }
        )

    summary = {
        "rows": int(total_rows),
        "columns": int(total_cols),
        "numerical_cols": len(grouped["numerical"]),
        "categorical_cols": len(grouped["categorical"]),
        "datetime_cols": len(grouped["datetime"]),
        "boolean_cols": len(grouped["boolean"]),
        "missing_cells": total_missing,
        "missing_pct": round(missing_pct_total, 2),
        "duplicate_rows": dup_count,
        "duplicate_pct": round(dup_pct, 2),
        "outlier_cells": total_outlier_cells,
        "outlier_rate": round(outlier_rate, 2),
        "constant_cols_count": len(constant_columns),
        "memory_bytes": dataframe_memory_bytes(df),
    }

    return {
        "score": overall_score,
        "grade": grade,
        "subscores": {
            "Completeness": round(completeness_score, 1),
            "Uniqueness": round(uniqueness_score, 1),
            "Type Consistency": round(consistency_score, 1),
            "Outlier Health": round(outlier_score, 1),
            "Schema Health": round(schema_score, 1),
        },
        "summary": summary,
        "missing_table": missing_table,
        "outlier_table": outlier_table,
        "uniqueness_table": uniqueness_table,
        "constant_columns": constant_columns,
        "high_cardinality_columns": high_cardinality_columns,
        "all_null_columns": all_null_columns,
        "type_issues": t_issues,
        "issues": issues,
        "recommendations": recommendations,
    }
