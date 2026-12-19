"""Configurable ML preprocessing pipeline with strict type validation and audit logs."""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, MinMaxScaler, StandardScaler

from modules.utils import now_timestamp


def apply_missing_imputation(
    df: pd.DataFrame,
    columns: List[str],
    strategy: str = "median",
    constant_value: Any = None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Impute missing values for preprocessing (non-destructive)."""
    result = df.copy(deep=True)
    valid_cols = [c for c in columns if c in result.columns]
    if not valid_cols:
        raise ValueError("Select at least one valid column for imputation.")

    applied = []
    skipped = []
    missing_before = int(result[valid_cols].isna().sum().sum())

    for col in valid_cols:
        if result[col].isna().sum() == 0:
            skipped.append(f"{col} (no missing)")
            continue
        is_num = pd.api.types.is_numeric_dtype(result[col]) and not pd.api.types.is_bool_dtype(result[col])

        if strategy == "mean":
            if not is_num:
                skipped.append(f"{col} (non-numeric)")
                continue
            val = result[col].mean()
            if pd.notna(val):
                result[col] = result[col].fillna(val)
                applied.append(col)
        elif strategy == "median":
            if not is_num:
                skipped.append(f"{col} (non-numeric)")
                continue
            val = result[col].median()
            if pd.notna(val):
                result[col] = result[col].fillna(val)
                applied.append(col)
        elif strategy == "most_frequent":
            modes = result[col].mode(dropna=True)
            if not modes.empty:
                result[col] = result[col].fillna(modes.iloc[0])
                applied.append(col)
        elif strategy == "constant":
            if constant_value is None or str(constant_value) == "":
                raise ValueError("Provide a constant value for constant imputation.")
            fill_val: Any = constant_value
            if is_num:
                try:
                    fill_val = float(constant_value)
                except (ValueError, TypeError) as exc:
                    raise ValueError(f"Column '{col}' is numeric; cannot fill with '{constant_value}'.") from exc
            result[col] = result[col].fillna(fill_val)
            applied.append(col)
        else:
            raise ValueError(f"Unknown imputation strategy: '{strategy}'.")

    if not applied:
        raise ValueError(f"Imputation skipped for all selected columns: {', '.join(skipped)}")

    missing_after = int(result[valid_cols].isna().sum().sum())
    return result, {
        "timestamp": now_timestamp(),
        "step": f"Imputation ({strategy})",
        "columns": applied,
        "details": f"Filled {missing_before - missing_after:,} missing cell(s) in {len(applied)} column(s)."
                   + (f" Skipped: {', '.join(skipped)}." if skipped else ""),
        "shape_after": f"{result.shape[0]} × {result.shape[1]}",
    }


def apply_label_encoding(
    df: pd.DataFrame,
    columns: List[str],
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Apply scikit-learn LabelEncoder to categorical/boolean columns."""
    result = df.copy(deep=True)
    valid_cols = [c for c in columns if c in result.columns]
    if not valid_cols:
        raise ValueError("Select at least one column for Label Encoding.")

    applied = []
    skipped = []
    for col in valid_cols:
        if pd.api.types.is_numeric_dtype(result[col]) and not pd.api.types.is_bool_dtype(result[col]):
            skipped.append(f"{col} (already numeric)")
            continue
        if pd.api.types.is_datetime64_any_dtype(result[col]):
            skipped.append(f"{col} (datetime)")
            continue
        encoder = LabelEncoder()
        non_null_mask = result[col].notna()
        if not non_null_mask.any():
            skipped.append(f"{col} (all null)")
            continue
        encoded_vals = encoder.fit_transform(result.loc[non_null_mask, col].astype(str))
        new_col = pd.Series(np.nan, index=result.index, dtype="float64")
        new_col.loc[non_null_mask] = encoded_vals.astype("float64")
        result[col] = new_col.astype("Int64") if not result[col].isna().any() else new_col
        applied.append(col)

    if not applied:
        raise ValueError(f"Label Encoding could not be applied. Skipped: {', '.join(skipped)}")

    return result, {
        "timestamp": now_timestamp(),
        "step": "Label Encoding",
        "columns": applied,
        "details": f"Label-encoded {len(applied)} column(s)."
                   + (f" Skipped: {', '.join(skipped)}." if skipped else ""),
        "shape_after": f"{result.shape[0]} × {result.shape[1]}",
    }


def apply_onehot_encoding(
    df: pd.DataFrame,
    columns: List[str],
    drop_first: bool = False,
    max_categories: int = 50,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Apply One-Hot Encoding safely to categorical/boolean columns with cardinality guard."""
    result = df.copy(deep=True)
    valid_cols = [c for c in columns if c in result.columns]
    if not valid_cols:
        raise ValueError("Select at least one column for One-Hot Encoding.")

    cols_before = result.shape[1]
    eligible = []
    skipped = []
    for col in valid_cols:
        if pd.api.types.is_numeric_dtype(result[col]) and not pd.api.types.is_bool_dtype(result[col]):
            skipped.append(f"{col} (numerical)")
            continue
        if pd.api.types.is_datetime64_any_dtype(result[col]):
            skipped.append(f"{col} (datetime)")
            continue
        n_unique = int(result[col].nunique(dropna=True))
        if n_unique == 0:
            skipped.append(f"{col} (all null)")
            continue
        if n_unique > max_categories:
            skipped.append(f"{col} ({n_unique} unique > limit {max_categories})")
            continue
        eligible.append(col)

    if not eligible:
        raise ValueError(f"One-Hot Encoding skipped for all selected columns: {', '.join(skipped)}")

    result = pd.get_dummies(result, columns=eligible, drop_first=drop_first, dtype=int)
    new_cols_added = result.shape[1] - cols_before + len(eligible)
    return result, {
        "timestamp": now_timestamp(),
        "step": "One-Hot Encoding",
        "columns": eligible,
        "details": f"Encoded {len(eligible)} column(s) into {new_cols_added} binary feature(s) (drop_first={drop_first})."
                   + (f" Skipped: {', '.join(skipped)}." if skipped else ""),
        "shape_after": f"{result.shape[0]} × {result.shape[1]}",
    }


def apply_scaling(
    df: pd.DataFrame,
    columns: List[str],
    scaler_type: str = "standard",
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Apply StandardScaler or MinMaxScaler strictly to numerical columns.
    Refuses categorical/datetime/boolean columns cleanly.
    """
    result = df.copy(deep=True)
    valid_cols = [c for c in columns if c in result.columns]
    if not valid_cols:
        raise ValueError("Select at least one numerical column for scaling.")

    if scaler_type == "standard":
        scaler = StandardScaler()
        label = "StandardScaler"
    elif scaler_type == "minmax":
        scaler = MinMaxScaler()
        label = "MinMaxScaler"
    else:
        raise ValueError(f"Unsupported scaler type: '{scaler_type}'.")

    applied = []
    skipped = []
    for col in valid_cols:
        if not pd.api.types.is_numeric_dtype(result[col]) or pd.api.types.is_bool_dtype(result[col]):
            skipped.append(f"{col} (non-numeric)")
            continue
        non_null_mask = result[col].notna()
        if non_null_mask.sum() < 2:
            skipped.append(f"{col} (fewer than 2 valid values)")
            continue
        values = result.loc[non_null_mask, col].astype(float).values.reshape(-1, 1)
        scaled = scaler.fit_transform(values).ravel()
        result[col] = np.nan
        result.loc[non_null_mask, col] = np.round(scaled, 6)
        applied.append(col)

    if not applied:
        raise ValueError(
            f"{label} can only be applied to numerical columns with at least 2 values. Skipped: {', '.join(skipped)}"
        )

    return result, {
        "timestamp": now_timestamp(),
        "step": label,
        "columns": applied,
        "details": f"Scaled {len(applied)} numerical column(s) with {label}."
                   + (f" Skipped: {', '.join(skipped)}." if skipped else ""),
        "shape_after": f"{result.shape[0]} × {result.shape[1]}",
    }
