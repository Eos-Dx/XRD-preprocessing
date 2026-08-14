"""Shared private primitives for Eos-Dx H5 container readers."""

from __future__ import annotations

from dataclasses import dataclass
import json
from typing import Any, Sequence

import h5py
import numpy as np
import pandas as pd

from .filter_ops import build_filter_mask


CALIBRANT_THICKNESS_COLUMN = "calibrant_thickness_mm"
CALIBRANT_THICKNESS_MIN_MM = 2.0
CALIBRANT_THICKNESS_MAX_MM = 40.0
SUPPORTED_H5_SCHEMA_VERSION = "0.3"
SUPPORTED_H5_FORMATS = frozenset({"xrd-session", "xrd-session-archive"})


@dataclass(frozen=True)
class H5SessionFilter:
    """Filter H5 session metadata before frame loading and DataFrame creation."""

    column: str
    op: str = "=="
    value: Any = None
    values: Sequence[Any] | set[Any] | None = None
    lower: Any = None
    upper: Any = None
    fallback: Any = None


def calibrant_thickness_h5_filters(
    *,
    column: str = CALIBRANT_THICKNESS_COLUMN,
    min_mm: float = CALIBRANT_THICKNESS_MIN_MM,
    max_mm: float = CALIBRANT_THICKNESS_MAX_MM,
) -> list[H5SessionFilter]:
    """Return H5-level calibrant-thickness filters before frame loading."""
    return [
        H5SessionFilter(column=column, op="notna"),
        H5SessionFilter(column=column, op=">=", value=float(min_mm)),
        H5SessionFilter(column=column, op="<=", value=float(max_mm)),
    ]


def _decode(value: Any) -> Any:
    if isinstance(value, bytes):
        return value.decode("utf-8")
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return [_decode(item) for item in value.tolist()]
    return value


def _attrs(obj: h5py.Group | h5py.Dataset, prefix: str = "") -> dict[str, Any]:
    return {f"{prefix}{key}": _decode(value) for key, value in obj.attrs.items()}


def _json_dataset(group: h5py.Group, name: str, default: Any = None) -> Any:
    if name not in group:
        return default
    return json.loads(_decode(group[name][()]))


def _scalar_fields(group: h5py.Group, prefix: str = "") -> dict[str, Any]:
    output: dict[str, Any] = {}
    for name, obj in group.items():
        if isinstance(obj, h5py.Dataset) and obj.shape == ():
            output[f"{prefix}{name}"] = _decode(obj[()])
    return output


def _first_child_by_prefix(group: h5py.Group | None, prefix: str):
    if group is None:
        return None
    for name in sorted(group):
        if name.startswith(prefix):
            return group[name]
    return None


def _dataset(group: h5py.Group, rel_path: str) -> np.ndarray | None:
    if rel_path not in group:
        return None
    obj = group[rel_path]
    if isinstance(obj, h5py.Dataset):
        return obj[()]
    return None


def _text_dataset(group: h5py.Group, rel_path: str) -> str | None:
    data = _dataset(group, rel_path)
    if data is None:
        return None
    return _decode(data)


def _set_index(set_name: str) -> int:
    parts = set_name.split("_", 2)
    if len(parts) < 2 or parts[0] != "set":
        raise ValueError(f"Cannot parse set index from {set_name!r}")
    return int(parts[1])


def _allowed_values(
    values: str | list[str] | tuple[str, ...] | set[str] | None,
) -> set[str] | None:
    if values is None:
        return None
    if isinstance(values, str):
        return {values.upper()}
    return {str(value).upper() for value in values}


def _matches_allowed(value: Any, allowed: set[str] | None) -> bool:
    if allowed is None:
        return True
    return str(value or "").upper() in allowed


def _timestamp(value: Any) -> pd.Timestamp | None:
    timestamp = pd.to_datetime(value, errors="coerce")
    if pd.isna(timestamp):
        return None
    return timestamp


def _matches_min_timestamp(value: Any, minimum: Any | None) -> bool:
    if minimum is None:
        return True
    timestamp = _timestamp(value)
    min_timestamp = _timestamp(minimum)
    if timestamp is None or min_timestamp is None:
        return False
    return timestamp >= min_timestamp


def _positive_float(value: Any) -> float | None:
    numeric = pd.to_numeric(pd.Series([value]), errors="coerce").iloc[0]
    if not np.isfinite(numeric) or float(numeric) <= 0:
        return None
    return float(numeric)


def _coerce_filter(spec: H5SessionFilter | dict[str, Any]) -> H5SessionFilter:
    if isinstance(spec, H5SessionFilter):
        return spec
    if isinstance(spec, dict):
        return H5SessionFilter(**spec)
    raise TypeError(f"Expected H5SessionFilter or dict, got {type(spec).__name__}.")


def _filter_mask(df: pd.DataFrame, filter_spec: H5SessionFilter) -> pd.Series:
    if filter_spec.column not in df.columns:
        if filter_spec.fallback is not None:
            return _filter_mask(df, _coerce_filter(filter_spec.fallback))
        raise ValueError(
            f"H5 session metadata is missing column {filter_spec.column!r}."
        )

    try:
        return build_filter_mask(
            df[filter_spec.column],
            op=filter_spec.op,
            value=filter_spec.value,
            values=filter_spec.values,
            lower=filter_spec.lower,
            upper=filter_spec.upper,
        )
    except ValueError as exc:
        message = str(exc)
        message = message.replace(
            "Invalid date filter value", "Invalid H5 date filter value"
        )
        message = message.replace(
            "Invalid date filter values", "Invalid H5 date filter values"
        )
        message = message.replace(
            "Unsupported filter op", "Unsupported H5 session filter op"
        )
        raise ValueError(message) from exc


def _row_matches_filters(
    row: dict[str, Any],
    filters: Sequence[H5SessionFilter | dict[str, Any]] | None,
) -> bool:
    if not filters:
        return True
    frame = pd.DataFrame([row])
    for filter_spec in (_coerce_filter(spec) for spec in filters):
        if not bool(_filter_mask(frame, filter_spec).iloc[0]):
            return False
    return True


def _standardize_clinical_ids(row: dict[str, Any]) -> None:
    if "patientId" not in row:
        row["patientId"] = (
            row.get("patient_clinical_name")
            or row.get("patient_name")
            or row.get("sample_patient_name")
            or row.get("patient_id")
            or row.get("patientID")
        )
    if "specimenId" not in row:
        row["specimenId"] = (
            row.get("sample_clinical_name")
            or row.get("name")
            or row.get("clinical_sample_name")
            or row.get("specimen_id")
            or row.get("specimenID")
        )
    for thickness_key in (
        "sample_thickness_mm",
        "sample_thickness",
        "thickness_raw_mm",
    ):
        sample_thickness_mm = _positive_float(row.get(thickness_key))
        if sample_thickness_mm is not None:
            row["sample_thickness_mm"] = sample_thickness_mm
            break
    else:
        row["sample_thickness_mm"] = np.nan


def _has_valid_sample_thickness(row: dict[str, Any]) -> bool:
    return _positive_float(row.get("sample_thickness_mm")) is not None


def _validate_clinical_ids(df: pd.DataFrame, *, frame_name: str) -> None:
    required = ["patientId", "specimenId"]
    missing = [column for column in required if column not in df.columns]
    if missing:
        raise ValueError(f"{frame_name} is missing required columns: {missing}")
    invalid = []
    for column in required:
        values = df[column]
        bad = values.isna() | values.astype(str).str.strip().eq("")
        if bool(bad.any()):
            invalid.append(column)
    if invalid:
        raise ValueError(f"{frame_name} has empty required clinical IDs: {invalid}")


def _validate_container_format(h5: h5py.File) -> tuple[str, str]:
    version = _decode(h5.attrs.get("schema_version"))
    fmt = _decode(h5.attrs.get("format"))
    if version != SUPPORTED_H5_SCHEMA_VERSION or fmt not in SUPPORTED_H5_FORMATS:
        raise ValueError(
            f"Unsupported container format: schema_version={version!r}, format={fmt!r}"
        )
    return str(version), str(fmt)
