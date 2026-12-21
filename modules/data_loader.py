"""Dynamic CSV/Excel loader and intelligent data type detection."""

from __future__ import annotations

import io
import re
import warnings
from typing import Any, BinaryIO, Dict, List, Optional, Tuple, Union

import chardet
import pandas as pd

SUPPORTED_EXTENSIONS = (".csv", ".xlsx", ".xls", ".xlsm")

BOOL_TRUE_VALUES = {"true", "yes", "y", "1", "t", "on"}
BOOL_FALSE_VALUES = {"false", "no", "n", "0", "f", "off"}
BOOL_ALL_VALUES = BOOL_TRUE_VALUES | BOOL_FALSE_VALUES

CURRENCY_NUMERIC_RE = re.compile(r"^\s*[\$\€\£]?\s*-?\d{1,3}(?:,\d{3})*(?:\.\d+)?\s*%?\s*$")
PLAIN_NUMERIC_RE = re.compile(r"^\s*-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?\s*$")


class DatasetLoadError(Exception):
    """Raised when a dataset file cannot be loaded or validated."""


def detect_encoding(raw_bytes: bytes) -> str:
    """Detect text encoding from raw bytes with safe fallbacks."""
    if not raw_bytes:
        return "utf-8"
    sample = raw_bytes[: min(len(raw_bytes), 200_000)]
    try:
        result = chardet.detect(sample)
        encoding = result.get("encoding")
        confidence = result.get("confidence", 0) or 0
        if encoding and confidence >= 0.5:
            return encoding
    except Exception:
        pass
    return "utf-8"


def get_excel_sheet_names(file_bytes: bytes) -> List[str]:
    """Return sheet names from an Excel file's raw bytes."""
    try:
        with pd.ExcelFile(io.BytesIO(file_bytes), engine="openpyxl") as xl:
            return list(xl.sheet_names)
    except Exception as exc:
        raise DatasetLoadError(
            f"Could not read Excel sheets. The file may be corrupted or in an unsupported legacy format. ({exc})"
        ) from exc


def load_dataset_bytes(
    file_bytes: bytes,
    filename: str,
    sheet_name: Optional[Union[str, int]] = 0,
    csv_separator: Optional[str] = None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Load CSV or Excel bytes into a pandas DataFrame with metadata and validation."""
    if not filename:
        raise DatasetLoadError("No filename was provided.")

    lower_name = filename.lower()
    if not lower_name.endswith(SUPPORTED_EXTENSIONS):
        supported = ", ".join(SUPPORTED_EXTENSIONS)
        raise DatasetLoadError(
            f"Unsupported file format for '{filename}'. Please upload one of: {supported}."
        )

    if not file_bytes or len(file_bytes.strip()) == 0:
        raise DatasetLoadError("The uploaded file is empty.")

    metadata: Dict[str, Any] = {
        "filename": filename,
        "format": "CSV" if lower_name.endswith(".csv") else "Excel",
        "size_bytes": len(file_bytes),
        "sheet_name": None,
        "encoding": None,
    }

    try:
        if lower_name.endswith(".csv"):
            df, encoding_used = _read_csv_safely(file_bytes, sep=csv_separator)
            metadata["encoding"] = encoding_used
        else:
            if lower_name.endswith(".xls") and not lower_name.endswith(".xlsx"):
                # Try openpyxl first, then inform user cleanly if legacy binary .xls requires xlrd.
                try:
                    df = pd.read_excel(io.BytesIO(file_bytes), sheet_name=sheet_name, engine="openpyxl")
                except Exception:
                    try:
                        df = pd.read_excel(io.BytesIO(file_bytes), sheet_name=sheet_name)
                    except ImportError as imp_exc:
                        raise DatasetLoadError(
                            "Legacy .xls format requires the optional 'xlrd' package. "
                            "Please re-save the workbook as .xlsx or CSV and re-upload."
                        ) from imp_exc
            else:
                df = pd.read_excel(io.BytesIO(file_bytes), sheet_name=sheet_name, engine="openpyxl")
            metadata["sheet_name"] = str(sheet_name)
    except DatasetLoadError:
        raise
    except pd.errors.EmptyDataError as exc:
        raise DatasetLoadError("The file contains no readable data.") from exc
    except pd.errors.ParserError as exc:
        raise DatasetLoadError(
            f"Could not parse '{filename}'. Check delimiters, quotes, or file integrity. ({exc})"
        ) from exc
    except Exception as exc:
        raise DatasetLoadError(
            f"Failed to load '{filename}'. The file may be corrupted or malformed. ({exc})"
        ) from exc

    df = _clean_column_names(df)

    if df.shape[1] == 0:
        raise DatasetLoadError("The dataset contains zero columns.")
    if df.shape[0] == 0:
        raise DatasetLoadError("The dataset contains headers only and zero data rows.")

    metadata["rows"] = int(df.shape[0])
    metadata["columns"] = int(df.shape[1])
    return df, metadata


def load_dataset_file(
    uploaded_file: Union[BinaryIO, str],
    filename: Optional[str] = None,
    sheet_name: Optional[Union[str, int]] = 0,
    csv_separator: Optional[str] = None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Convenience loader accepting a file-like object or filesystem path."""
    if isinstance(uploaded_file, str):
        path = uploaded_file
        with open(path, "rb") as fh:
            raw = fh.read()
        return load_dataset_bytes(raw, filename or path, sheet_name=sheet_name, csv_separator=csv_separator)

    raw = uploaded_file.read()
    if hasattr(uploaded_file, "seek"):
        uploaded_file.seek(0)
    resolved_name = filename or getattr(uploaded_file, "name", "uploaded_dataset.csv")
    return load_dataset_bytes(raw, resolved_name, sheet_name=sheet_name, csv_separator=csv_separator)


def _read_csv_safely(file_bytes: bytes, sep: Optional[str] = None) -> Tuple[pd.DataFrame, str]:
    """Read CSV bytes trying detected encoding and common fallbacks."""
    detected = detect_encoding(file_bytes)
    candidates: List[str] = []
    for enc in [detected, "utf-8-sig", "utf-8", "latin-1", "cp1252"]:
        if enc and enc.lower() not in [c.lower() for c in candidates]:
            candidates.append(enc)

    last_err: Optional[Exception] = None
    for enc in candidates:
        try:
            kwargs: Dict[str, Any] = {
                "encoding": enc,
                "low_memory": False,
                "na_values": ["", "NA", "N/A", "null", "NULL", "None", "nan", "NaN", "?", "-"],
                "keep_default_na": True,
            }
            if sep and sep != "auto":
                kwargs["sep"] = sep
            else:
                kwargs["sep"] = None
                kwargs["engine"] = "python"
            try:
                df = pd.read_csv(io.BytesIO(file_bytes), **kwargs)
            except Exception:
                # Retry with fast C engine & comma delimiter if sniffer struggles
                kwargs.pop("engine", None)
                kwargs["sep"] = ","
                df = pd.read_csv(io.BytesIO(file_bytes), **kwargs)
            return df, enc
        except UnicodeDecodeError as exc:
            last_err = exc
            continue
        except pd.errors.EmptyDataError:
            raise
        except Exception as exc:
            last_err = exc
            continue

    raise DatasetLoadError(
        f"Unable to decode or parse CSV file with supported encodings. ({last_err})"
    )


def _clean_column_names(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure column names are unique, stripped strings."""
    cleaned = df.copy()
    new_cols: List[str] = []
    seen: Dict[str, int] = {}
    for idx, col in enumerate(cleaned.columns):
        name = str(col).strip()
        if not name or name.lower().startswith("unnamed:"):
            name = f"column_{idx + 1}"
        if name in seen:
            seen[name] += 1
            unique_name = f"{name}_{seen[name]}"
        else:
            seen[name] = 0
            unique_name = name
        new_cols.append(unique_name)
    cleaned.columns = new_cols
    return cleaned


def _looks_like_boolean_strings(sample: pd.Series) -> bool:
    """Check whether non-null string values represent a boolean column."""
    normalized = sample.astype(str).str.strip().str.lower().unique()
    if len(normalized) == 0 or len(normalized) > 2:
        return False
    return set(normalized).issubset(BOOL_ALL_VALUES)


def _looks_like_numeric_strings(sample: pd.Series) -> Tuple[bool, float]:
    """Return (is_numeric_like, parse_ratio) for a sample of non-null string values."""
    str_vals = sample.astype(str).str.strip()
    if str_vals.empty:
        return False, 0.0
    # Strip common currency/comma/% formatting
    matches = str_vals.apply(
        lambda v: bool(PLAIN_NUMERIC_RE.match(v) or CURRENCY_NUMERIC_RE.match(v))
    )
    ratio = float(matches.mean())
    return ratio >= 0.85, ratio


def _looks_like_datetime_strings(sample: pd.Series) -> Tuple[bool, float]:
    """Return (is_datetime_like, parse_ratio) while avoiding false positives on plain numbers."""
    str_vals = sample.astype(str).str.strip()
    if str_vals.empty:
        return False, 0.0

    # Require some date-like delimiter/word so plain integers ("2020") aren't treated as timestamps
    date_hint_re = re.compile(
        r"(\d{4}[-/]\d{1,2}[-/]\d{1,2})|"
        r"(\d{1,2}[-/]\d{1,2}[-/]\d{2,4})|"
        r"(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)|"
        r"(\d{2}:\d{2})",
        re.IGNORECASE,
    )
    hint_ratio = float(str_vals.apply(lambda v: bool(date_hint_re.search(v))).mean())
    if hint_ratio < 0.6:
        return False, 0.0

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            parsed = pd.to_datetime(str_vals, errors="coerce", format="mixed")
        except Exception:
            try:
                parsed = pd.to_datetime(str_vals, errors="coerce")
            except Exception:
                return False, 0.0

    parse_ratio = float(parsed.notna().mean())
    return parse_ratio >= 0.80, parse_ratio


def detect_column_types(df: pd.DataFrame) -> Tuple[Dict[str, str], List[Dict[str, str]]]:
    """
    Intelligently detect semantic types for every column and flag potentially
    misclassified columns (e.g. numeric or datetime values stored as text).

    Returns:
        detected_types: dict mapping column -> 'numerical'|'categorical'|'datetime'|'boolean'
        issues: list of dicts with keys {'column', 'current_dtype', 'suggested_type', 'reason'}
    """
    detected: Dict[str, str] = {}
    issues: List[Dict[str, str]] = []

    for col in df.columns:
        series = df[col]
        dtype_str = str(series.dtype)
        non_null = series.dropna()

        if non_null.empty:
            if pd.api.types.is_numeric_dtype(series):
                detected[col] = "numerical"
            elif pd.api.types.is_datetime64_any_dtype(series):
                detected[col] = "datetime"
            elif pd.api.types.is_bool_dtype(series):
                detected[col] = "boolean"
            else:
                detected[col] = "categorical"
            continue

        sample = non_null.sample(min(len(non_null), 400), random_state=42)

        # Native boolean
        if pd.api.types.is_bool_dtype(series):
            detected[col] = "boolean"
            continue

        # Native datetime
        if pd.api.types.is_datetime64_any_dtype(series):
            detected[col] = "datetime"
            continue

        # Native numerical
        if pd.api.types.is_numeric_dtype(series):
            unique_vals = set(non_null.unique())
            if len(unique_vals) <= 2 and unique_vals.issubset({0, 1, 0.0, 1.0}):
                detected[col] = "boolean"
                issues.append(
                    {
                        "column": col,
                        "current_dtype": dtype_str,
                        "suggested_type": "boolean",
                        "reason": "Contains only binary 0/1 values stored as numeric.",
                    }
                )
            else:
                detected[col] = "numerical"
            continue

        # Object / string / category columns — inspect contents
        if _looks_like_boolean_strings(sample):
            detected[col] = "boolean"
            issues.append(
                {
                    "column": col,
                    "current_dtype": dtype_str,
                    "suggested_type": "boolean",
                    "reason": "Boolean-like text values (e.g., Yes/No, True/False) stored as text.",
                }
            )
            continue

        is_num, num_ratio = _looks_like_numeric_strings(sample)
        if is_num:
            detected[col] = "numerical"
            issues.append(
                {
                    "column": col,
                    "current_dtype": dtype_str,
                    "suggested_type": "numerical",
                    "reason": f"{num_ratio * 100:.0f}% of sampled values look numeric (may contain commas/symbols) but are stored as '{dtype_str}'.",
                }
            )
            continue

        is_dt, dt_ratio = _looks_like_datetime_strings(sample)
        if is_dt:
            detected[col] = "datetime"
            issues.append(
                {
                    "column": col,
                    "current_dtype": dtype_str,
                    "suggested_type": "datetime",
                    "reason": f"{dt_ratio * 100:.0f}% of sampled values look like dates/timestamps stored as '{dtype_str}'.",
                }
            )
            continue

        # Otherwise categorical
        detected[col] = "categorical"

        # Flag partially mixed numeric-in-object columns (30%–84% numeric)
        if 0.30 <= num_ratio < 0.85:
            issues.append(
                {
                    "column": col,
                    "current_dtype": dtype_str,
                    "suggested_type": "categorical (mixed)",
                    "reason": f"Mixed data detected: {num_ratio * 100:.0f}% of sampled values appear numeric alongside text values.",
                }
            )

    return detected, issues


def get_column_type_summary(
    df: pd.DataFrame,
    effective_types: Dict[str, str],
) -> pd.DataFrame:
    """Build a structured schema overview table for the Data Explorer."""
    rows = []
    total_rows = len(df)
    for col in df.columns:
        s = df[col]
        missing = int(s.isna().sum())
        missing_pct = (missing / total_rows * 100.0) if total_rows else 0.0
        n_unique = int(s.nunique(dropna=True))
        sample_vals = ", ".join(str(v) for v in s.dropna().head(3).tolist())
        if len(sample_vals) > 55:
            sample_vals = sample_vals[:52] + "..."
        rows.append(
            {
                "Column": col,
                "Detected Type": effective_types.get(col, "categorical").title(),
                "Pandas Dtype": str(s.dtype),
                "Non-Null": int(s.notna().sum()),
                "Missing": missing,
                "Missing %": round(missing_pct, 2),
                "Unique Values": n_unique,
                "Sample Values": sample_vals,
            }
        )
    return pd.DataFrame(rows)