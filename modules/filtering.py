"""Dynamic, dataset-independent interactive filtering engine."""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import pandas as pd


def apply_filters(
    df: pd.DataFrame,
    filter_configs: Dict[str, Dict[str, Any]],
    effective_types: Dict[str, str],
) -> Tuple[pd.DataFrame, List[str]]:
    """
    Apply multiple dynamic column filters to df.

    filter_configs maps column -> dict:
      - numerical: {'type': 'numerical', 'min': float, 'max': float, 'include_nulls': bool}
      - categorical: {'type': 'categorical', 'values': list, 'include_nulls': bool}
      - datetime: {'type': 'datetime', 'start': date/str, 'end': date/str, 'include_nulls': bool}
      - boolean: {'type': 'boolean', 'values': list, 'include_nulls': bool}

    Returns:
        (filtered_df, active_descriptions)
    """
    if df is None or df.empty or not filter_configs:
        return df.copy() if df is not None else pd.DataFrame(), []

    mask = pd.Series(True, index=df.index)
    descriptions: List[str] = []

    for col, cfg in filter_configs.items():
        if col not in df.columns or not cfg:
            continue

        col_type = cfg.get("type") or effective_types.get(col, "categorical")
        include_nulls = bool(cfg.get("include_nulls", True))
        series = df[col]

        if col_type == "numerical":
            num_s = pd.to_numeric(series, errors="coerce")
            low = cfg.get("min")
            high = cfg.get("max")
            if low is None or high is None:
                continue
            col_mask = (num_s >= low) & (num_s <= high)
            if include_nulls:
                col_mask = col_mask | num_s.isna()
            mask = mask & col_mask
            descriptions.append(f"{col}: [{low:,.2f}, {high:,.2f}]" + (" (+nulls)" if include_nulls else ""))

        elif col_type == "categorical":
            values = cfg.get("values")
            if values is None or len(values) == 0:
                continue
            str_vals = {str(v) for v in values}
            col_mask = series.astype(str).isin(str_vals) & series.notna()
            if include_nulls:
                col_mask = col_mask | series.isna()
            mask = mask & col_mask
            preview = ", ".join(list(str_vals)[:3])
            if len(str_vals) > 3:
                preview += f" (+{len(str_vals) - 3} more)"
            descriptions.append(f"{col} in [{preview}]")

        elif col_type == "boolean":
            values = cfg.get("values")
            if values is None or len(values) == 0:
                continue
            bool_strs = {str(v).strip().lower() for v in values}
            col_mask = series.astype(str).str.strip().str.lower().isin(bool_strs) & series.notna()
            if include_nulls:
                col_mask = col_mask | series.isna()
            mask = mask & col_mask
            descriptions.append(f"{col} in {list(values)}")

        elif col_type == "datetime":
            dt_s = pd.to_datetime(series, errors="coerce")
            start = cfg.get("start")
            end = cfg.get("end")
            if start is None or end is None:
                continue
            start_ts = pd.Timestamp(start)
            end_ts = pd.Timestamp(end) + pd.Timedelta(hours=23, minutes=59, seconds=59)
            col_mask = (dt_s >= start_ts) & (dt_s <= end_ts)
            if include_nulls:
                col_mask = col_mask | dt_s.isna()
            mask = mask & col_mask
            descriptions.append(f"{col}: {start_ts.date()} to {end_ts.date()}")

    return df.loc[mask].copy(), descriptions


def get_filter_bounds(df: pd.DataFrame, col: str, col_type: str) -> Dict[str, Any]:
    """Compute safe UI widget bounds for a given column and semantic type."""
    if col not in df.columns:
        return {}
    series = df[col]
    if col_type == "numerical":
        num_s = pd.to_numeric(series, errors="coerce").dropna()
        if num_s.empty:
            return {}
        return {
            "min": float(num_s.min()),
            "max": float(num_s.max()),
            "has_nulls": bool(series.isna().any()),
        }
    if col_type == "datetime":
        dt_s = pd.to_datetime(series, errors="coerce").dropna()
        if dt_s.empty:
            return {}
        return {
            "min": dt_s.min().date(),
            "max": dt_s.max().date(),
            "has_nulls": bool(series.isna().any()),
        }
    if col_type == "boolean":
        vals = sorted(series.dropna().unique().tolist(), key=lambda x: str(x))
        return {"values": vals, "has_nulls": bool(series.isna().any())}

    vals = sorted(series.dropna().astype(str).unique().tolist())
    return {"values": vals, "has_nulls": bool(series.isna().any()), "n_unique": len(vals)}
