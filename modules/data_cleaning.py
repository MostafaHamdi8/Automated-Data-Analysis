"""Configurable data cleaning operations with non-destructive copies and audit logging."""

from __future__ import annotations

import warnings
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from modules.data_quality import detect_outliers_iqr
from modules.utils import now_timestamp


def get_missing_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Return missing values count and percentage for every column containing nulls."""
    total_rows = len(df)
    rows = []
    for col in df.columns:
        cnt = int(df[col].isna().sum())
        pct = (cnt / total_rows * 100.0) if total_rows else 0.0
        rows.append(
            {
                "Column": col,
                "Dtype": str(df[col].dtype),
                "Missing Count": cnt,
                "Missing %": round(pct, 2),
                "Valid Count": int(total_rows - cnt),
            }
        )
    summary = pd.DataFrame(rows)
    return summary.sort_values(by=["Missing Count", "Column"], ascending=[False, True]).reset_index(drop=True)


def handle_missing_values(
    df: pd.DataFrame,
    columns: List[str],
    strategy: str,
    constant_value: Any = None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Apply a missing value handling strategy to selected columns on a copy of df.

    Supported strategies:
        - 'mean': numerical mean imputation
        - 'median': numerical median imputation
        - 'mode': most frequent value imputation
        - 'constant': fill with provided constant_value
        - 'drop_rows': drop rows where any selected column is null
        - 'drop_columns': drop the selected columns
    """
    result = df.copy(deep=True)
    valid_cols = [c for c in columns if c in result.columns]
    if not valid_cols:
        raise ValueError("Please select at least one valid column.")

    rows_before, cols_before = result.shape
    missing_before = int(result[valid_cols].isna().sum().sum())
    skipped: List[str] = []
    applied: List[str] = []

    if strategy == "drop_rows":
        result = result.dropna(subset=valid_cols).reset_index(drop=True)
        applied = valid_cols
    elif strategy == "drop_columns":
        result = result.drop(columns=valid_cols)
        applied = valid_cols
    elif strategy == "mean":
        for col in valid_cols:
            if pd.api.types.is_numeric_dtype(result[col]) and not pd.api.types.is_bool_dtype(result[col]):
                val = result[col].mean()
                if pd.notna(val):
                    result[col] = result[col].fillna(val)
                    applied.append(col)
                else:
                    skipped.append(f"{col} (all null)")
            else:
                skipped.append(f"{col} (non-numeric)")
    elif strategy == "median":
        for col in valid_cols:
            if pd.api.types.is_numeric_dtype(result[col]) and not pd.api.types.is_bool_dtype(result[col]):
                val = result[col].median()
                if pd.notna(val):
                    result[col] = result[col].fillna(val)
                    applied.append(col)
                else:
                    skipped.append(f"{col} (all null)")
            else:
                skipped.append(f"{col} (non-numeric)")
    elif strategy == "mode":
        for col in valid_cols:
            modes = result[col].mode(dropna=True)
            if not modes.empty:
                result[col] = result[col].fillna(modes.iloc[0])
                applied.append(col)
            else:
                skipped.append(f"{col} (no mode)")
    elif strategy == "constant":
        if constant_value is None or str(constant_value) == "":
            raise ValueError("Please provide a non-empty constant replacement value.")
        for col in valid_cols:
            fill_val = _coerce_constant_for_series(result[col], constant_value)
            result[col] = result[col].fillna(fill_val)
            applied.append(col)
    else:
        raise ValueError(f"Unsupported missing value strategy: {strategy}")

    if not applied and strategy not in ("drop_rows", "drop_columns"):
        raise ValueError(
            f"Strategy '{strategy}' could not be applied to any selected column. Skipped: {', '.join(skipped)}"
        )

    rows_after, cols_after = result.shape
    remaining_cols = [c for c in valid_cols if c in result.columns]
    missing_after = int(result[remaining_cols].isna().sum().sum()) if remaining_cols else 0

    log_entry = {
        "timestamp": now_timestamp(),
        "operation": f"Missing Values ({strategy})",
        "columns": applied,
        "skipped": skipped,
        "missing_before": missing_before,
        "missing_after": missing_after,
        "rows_before": rows_before,
        "rows_after": rows_after,
        "cols_before": cols_before,
        "cols_after": cols_after,
        "details": (
            f"Applied '{strategy}' on {len(applied)} column(s). "
            + (f"Value={constant_value}. " if strategy == "constant" else "")
            + (f"Skipped: {', '.join(skipped)}." if skipped else "")
        ).strip(),
    }
    return result, log_entry


def _coerce_constant_for_series(series: pd.Series, value: Any) -> Any:
    """Coerce a user-supplied constant value to match a column's dtype safely."""
    if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
        try:
            return float(value) if pd.api.types.is_float_dtype(series) else int(float(value))
        except (ValueError, TypeError) as exc:
            raise ValueError(
                f"Cannot fill numeric column '{series.name}' with non-numeric constant '{value}'."
            ) from exc
    if pd.api.types.is_bool_dtype(series):
        lower = str(value).strip().lower()
        if lower in ("true", "1", "yes", "t"):
            return True
        if lower in ("false", "0", "no", "f"):
            return False
        raise ValueError(
            f"Cannot fill boolean column '{series.name}' with '{value}'. Use True or False."
        )
    if pd.api.types.is_datetime64_any_dtype(series):
        parsed = pd.to_datetime(value, errors="coerce")
        if pd.isna(parsed):
            raise ValueError(
                f"Cannot fill datetime column '{series.name}' with invalid date '{value}'."
            )
        return parsed
    return str(value)


def remove_duplicates(
    df: pd.DataFrame,
    subset: Optional[List[str]] = None,
    keep: str = "first",
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Remove duplicate rows safely on a copy of df."""
    result = df.copy(deep=True)
    rows_before, cols_before = result.shape
    valid_subset = [c for c in (subset or []) if c in result.columns] or None
    dup_before = int(result.duplicated(subset=valid_subset, keep=keep).sum())

    if dup_before == 0:
        return result, {
            "timestamp": now_timestamp(),
            "operation": "Remove Duplicates",
            "columns": valid_subset or ["ALL"],
            "rows_before": rows_before,
            "rows_after": rows_before,
            "cols_before": cols_before,
            "cols_after": cols_before,
            "details": "No duplicate rows found; dataset unchanged.",
        }

    result = result.drop_duplicates(subset=valid_subset, keep=keep).reset_index(drop=True)
    rows_after = len(result)
    return result, {
        "timestamp": now_timestamp(),
        "operation": "Remove Duplicates",
        "columns": valid_subset or ["ALL"],
        "rows_before": rows_before,
        "rows_after": rows_after,
        "cols_before": cols_before,
        "cols_after": cols_before,
        "details": f"Removed {rows_before - rows_after:,} duplicate row(s) (keep='{keep}').",
    }


def convert_column_type(
    df: pd.DataFrame,
    column: str,
    target_type: str,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Convert a column to a target dtype safely.

    target_type options: 'numeric', 'integer', 'float', 'categorical', 'string', 'datetime', 'boolean'
    """
    if column not in df.columns:
        raise ValueError(f"Column '{column}' does not exist.")

    result = df.copy(deep=True)
    old_dtype = str(result[column].dtype)
    rows_before, cols_before = result.shape
    nulls_before = int(result[column].isna().sum())

    if target_type in ("numeric", "float", "integer"):
        cleaned = result[column]
        if cleaned.dtype == "object" or pd.api.types.is_string_dtype(cleaned):
            cleaned = (
                cleaned.astype(str)
                .str.replace(r"[\$\€\£,%\s]", "", regex=True)
                .replace({"nan": np.nan, "None": np.nan, "": np.nan})
            )
        converted = pd.to_numeric(cleaned, errors="coerce")
        if converted.notna().sum() == 0 and result[column].notna().sum() > 0:
            raise ValueError(
                f"Cannot convert '{column}' to {target_type}: no values could be parsed as numbers."
            )
        if target_type == "integer":
            result[column] = converted.round().astype("Int64")
        else:
            result[column] = converted.astype("float64")
    elif target_type == "datetime":
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                converted = pd.to_datetime(result[column], errors="coerce", format="mixed")
            except Exception:
                converted = pd.to_datetime(result[column], errors="coerce")
        if converted.notna().sum() == 0 and result[column].notna().sum() > 0:
            raise ValueError(
                f"Cannot convert '{column}' to datetime: no values matched a recognizable date format."
            )
        result[column] = converted
    elif target_type == "boolean":
        true_map = {"true": True, "1": True, "1.0": True, "yes": True, "y": True, "t": True, "on": True}
        false_map = {"false": False, "0": False, "0.0": False, "no": False, "n": False, "f": False, "off": False}
        mapping = {**true_map, **false_map}
        converted = result[column].map(
            lambda v: mapping.get(str(v).strip().lower(), pd.NA) if pd.notna(v) else pd.NA
        )
        if converted.notna().sum() == 0 and result[column].notna().sum() > 0:
            raise ValueError(
                f"Cannot convert '{column}' to boolean: expected values like True/False, Yes/No, or 1/0."
            )
        result[column] = converted.astype("boolean")
    elif target_type == "categorical":
        result[column] = result[column].astype("category")
    elif target_type == "string":
        result[column] = result[column].astype("string")
    else:
        raise ValueError(f"Unsupported target data type: '{target_type}'.")

    nulls_after = int(result[column].isna().sum())
    new_nulls = max(0, nulls_after - nulls_before)
    new_dtype = str(result[column].dtype)

    log_entry = {
        "timestamp": now_timestamp(),
        "operation": "Type Conversion",
        "columns": [column],
        "rows_before": rows_before,
        "rows_after": rows_before,
        "cols_before": cols_before,
        "cols_after": cols_before,
        "details": (
            f"Converted '{column}' from {old_dtype} to {new_dtype}."
            + (f" ({new_nulls:,} unparseable value(s) coerced to NaN.)" if new_nulls else "")
        ),
    }
    return result, log_entry


def handle_outliers_iqr(
    df: pd.DataFrame,
    columns: List[str],
    action: str = "cap",
    factor: float = 1.5,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Detect and handle outliers using the IQR method.

    action options:
        - 'keep': detect only, return unmodified copy
        - 'cap': clip values to [Q1 - factor*IQR, Q3 + factor*IQR]
        - 'remove': drop rows containing outliers in any selected column
    """
    result = df.copy(deep=True)
    valid_cols = [
        c for c in columns
        if c in result.columns
        and pd.api.types.is_numeric_dtype(result[c])
        and not pd.api.types.is_bool_dtype(result[c])
    ]
    if not valid_cols:
        raise ValueError("Please select at least one numerical column for IQR outlier handling.")

    rows_before, cols_before = result.shape
    outlier_summary: Dict[str, int] = {}

    if action == "keep":
        for col in valid_cols:
            outlier_summary[col] = detect_outliers_iqr(result[col], factor=factor)["count"]
        details = f"Kept all outliers (factor={factor}). Detected counts: {outlier_summary}."
    elif action == "cap":
        total_capped = 0
        for col in valid_cols:
            info = detect_outliers_iqr(result[col], factor=factor)
            if info["count"] > 0 and info["lower_bound"] is not None:
                result[col] = result[col].clip(lower=info["lower_bound"], upper=info["upper_bound"])
                outlier_summary[col] = info["count"]
                total_capped += info["count"]
        details = f"Capped {total_capped:,} outlier value(s) across {len(outlier_summary)} column(s) (IQR×{factor})."
    elif action == "remove":
        combined_mask = pd.Series(False, index=result.index)
        for col in valid_cols:
            info = detect_outliers_iqr(result[col], factor=factor)
            if info["count"] > 0 and info["lower_bound"] is not None:
                col_num = pd.to_numeric(result[col], errors="coerce")
                col_mask = (col_num < info["lower_bound"]) | (col_num > info["upper_bound"])
                outlier_summary[col] = int(col_mask.sum())
                combined_mask = combined_mask | col_mask
        result = result.loc[~combined_mask].reset_index(drop=True)
        details = f"Removed {rows_before - len(result):,} row(s) containing outliers (IQR×{factor})."
    else:
        raise ValueError(f"Unsupported outlier action: '{action}'. Use 'keep', 'cap', or 'remove'.")

    log_entry = {
        "timestamp": now_timestamp(),
        "operation": f"Outlier Handling ({action})",
        "columns": valid_cols,
        "rows_before": rows_before,
        "rows_after": len(result),
        "cols_before": cols_before,
        "cols_after": cols_before,
        "details": details,
    }
    return result, log_entry


def compare_dataframes(before_df: pd.DataFrame, after_df: pd.DataFrame) -> pd.DataFrame:
    """Create a clear before-and-after comparison summary table."""
    def _metrics(d: pd.DataFrame) -> Dict[str, Any]:
        cells = d.shape[0] * d.shape[1]
        missing = int(d.isna().sum().sum()) if cells else 0
        missing_pct = (missing / cells * 100.0) if cells else 0.0
        dups = int(d.duplicated().sum()) if not d.empty else 0
        mem_mb = d.memory_usage(deep=True).sum() / (1024 * 1024)
        return {
            "Rows": int(d.shape[0]),
            "Columns": int(d.shape[1]),
            "Missing Cells": missing,
            "Missing %": round(missing_pct, 2),
            "Duplicate Rows": dups,
            "Memory (MB)": round(float(mem_mb), 3),
        }

    b = _metrics(before_df)
    a = _metrics(after_df)
    rows = []
    for k in b:
        diff = a[k] - b[k]
        if isinstance(diff, float):
            diff_str = f"{diff:+.3f}" if k == "Memory (MB)" else f"{diff:+.2f}"
        else:
            diff_str = f"{diff:+,}"
        rows.append({"Metric": k, "Before": b[k], "After": a[k], "Change": diff_str})
    return pd.DataFrame(rows)
