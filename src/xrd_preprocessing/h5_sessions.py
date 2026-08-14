"""H5 session metadata discovery and filtering without detector-frame loading."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any, Sequence

import h5py
import numpy as np
import pandas as pd

from ._h5_common import (
    H5SessionFilter,
    _allowed_values,
    _attrs,
    _coerce_filter,
    _decode,
    _filter_mask,
    _json_dataset,
    _positive_float,
    _scalar_fields,
    _text_dataset,
    _validate_container_format,
)
from ._h5_poni import poni_geometry


PROMOTED_ARCHIVE_GROUP_FIELDS = (
    "calibrant_thickness_mm",
    "calibrant_thickness_source",
    "calibrant_thickness_rule",
    "calibrant_thickness_effective_date",
    "calibrant_thickness_backfilled_at",
    "kbeta_absent",
    "xray_spectrum",
    "product_batch_usable",
    "product_batch_id",
    "human1_data_batch",
    "product_protocol_version",
)


def _set_category(set_group: h5py.Group) -> str:
    return str(
        _decode(
            set_group.attrs.get(
                "measurement_type_category",
                set_group.attrs.get("category", ""),
            )
        )
        or ""
    ).upper()


def _set_sample_thickness_mm(set_group: h5py.Group) -> float | None:
    for key in ("sample_thickness_mm", "sample_thickness", "thickness_raw_mm"):
        value = _positive_float(set_group.attrs.get(key))
        if value is not None:
            return value
    acquisition = set_group.get("acquisition")
    if isinstance(acquisition, h5py.Group):
        acquisition_fields = _scalar_fields(acquisition)
        for key in ("sample_thickness_mm", "sample_thickness", "thickness_raw_mm"):
            value = _positive_float(acquisition_fields.get(key))
            if value is not None:
                return value
    metadata_fields = _json_dataset(set_group, "metadata", default={})
    if isinstance(metadata_fields, dict):
        for key in ("sample_thickness_mm", "sample_thickness", "thickness_raw_mm"):
            value = _positive_float(metadata_fields.get(key))
            if value is not None:
                return value
    return None


def _session_sample_set_summary(session: h5py.Group) -> dict[str, Any]:
    sets = session.get("sets")
    if not isinstance(sets, h5py.Group):
        return {}

    q_min_values: list[float] = []
    q_max_values: list[float] = []
    distance_values: list[float] = []
    sample_set_count = 0
    sample_poni_count = 0
    valid_poni_count = 0
    invalid_poni_count = 0
    first_poni_error: str | None = None
    sample_thickness_count = 0
    sample_thickness_values: list[float] = []
    for set_name in sorted(sets):
        set_group = sets[set_name]
        if not isinstance(set_group, h5py.Group):
            continue
        category = _set_category(set_group)
        if category and category != "SAMPLE":
            continue
        sample_set_count += 1
        sample_thickness = _set_sample_thickness_mm(set_group)
        if sample_thickness is not None:
            sample_thickness_count += 1
            sample_thickness_values.append(sample_thickness)
        poni_text = _text_dataset(set_group, "artifacts/poni")
        if poni_text is None:
            continue
        sample_poni_count += 1
        geometry = poni_geometry(poni_text)
        if geometry.status == "valid":
            valid_poni_count += 1
        elif geometry.status == "invalid":
            invalid_poni_count += 1
            first_poni_error = first_poni_error or geometry.error
        q_min_values.append(geometry.q_min_nm_inv)
        q_max_values.append(geometry.q_max_nm_inv)
        distance_values.append(geometry.calculated_distance_m)

    finite_q_min = [value for value in q_min_values if np.isfinite(value)]
    finite_q_max = [value for value in q_max_values if np.isfinite(value)]
    finite_distance = [value for value in distance_values if np.isfinite(value)]
    finite_thickness = [
        value for value in sample_thickness_values if np.isfinite(value)
    ]
    if invalid_poni_count:
        poni_status = "invalid"
        poni_error_code = "geometry_parse_failed"
        poni_error = first_poni_error
    elif sample_set_count == 0 or sample_poni_count < sample_set_count:
        poni_status = "missing"
        poni_error_code = "missing_poni"
        poni_error = None
    else:
        poni_status = "valid"
        poni_error_code = None
        poni_error = None
    return {
        "h5_sample_set_count": int(sample_set_count),
        "h5_sample_poni_count": int(sample_poni_count),
        "h5_sample_all_sets_have_poni": bool(
            sample_set_count > 0 and sample_set_count == sample_poni_count
        ),
        "h5_sample_valid_poni_count": int(valid_poni_count),
        "h5_sample_invalid_poni_count": int(invalid_poni_count),
        "h5_sample_all_sets_have_valid_poni": bool(
            sample_set_count > 0 and sample_set_count == valid_poni_count
        ),
        "poni_geometry_status": poni_status,
        "poni_geometry_error_code": poni_error_code,
        "poni_geometry_error": poni_error,
        "h5_sample_thickness_count": int(sample_thickness_count),
        "h5_sample_all_sets_have_thickness": bool(
            sample_set_count > 0 and sample_set_count == sample_thickness_count
        ),
        "sample_thickness_mm_min": (
            float(np.nanmin(finite_thickness)) if finite_thickness else np.nan
        ),
        "sample_thickness_mm_max": (
            float(np.nanmax(finite_thickness)) if finite_thickness else np.nan
        ),
        "poni_q_min_nm_inv": float(np.nanmin(finite_q_min)) if finite_q_min else np.nan,
        "poni_q_max_nm_inv": float(np.nanmin(finite_q_max)) if finite_q_max else np.nan,
        "poni_q_max_nm_inv_max": (
            float(np.nanmax(finite_q_max)) if finite_q_max else np.nan
        ),
        "poni_calculated_distance_m": (
            float(np.nanmax(finite_distance)) if finite_distance else np.nan
        ),
    }


def _session_metadata_row(
    *,
    file_path: Path,
    container_attrs: dict[str, Any],
    session: h5py.Group,
    archive_group_name: str | None = None,
    archive_group_attrs: dict[str, Any] | None = None,
    archive_session_name: str | None = None,
) -> dict[str, Any]:
    row = {
        "source_file": str(file_path),
        "schema_version": container_attrs.get("schema_version"),
        "container_format": container_attrs.get("format"),
        "session_path": session.name,
    }
    row.update(_attrs(session))
    row.setdefault("format", row["container_format"])
    sample = session.get("sample")
    if isinstance(sample, h5py.Group):
        sample_attrs = _attrs(sample)
        for key, value in sample_attrs.items():
            row[f"sample_{key}"] = value
        for key in (
            "additional_info",
            "age",
            "biopsy",
            "birads",
            "birads_category",
            "breast_density",
            "mri",
            "race_ethnicity",
            "side",
            "specimen_status",
        ):
            if key in sample_attrs:
                row[key] = sample_attrs[key]
        patient_name = _text_dataset(sample, "patient_name")
        specimen_name = _text_dataset(sample, "name")
        sample_type = _text_dataset(sample, "sample_type")
        if patient_name is not None:
            row["patientId"] = patient_name
            row["patient_name"] = patient_name
        if specimen_name is not None:
            row["specimenId"] = specimen_name
            row["name"] = specimen_name
        if sample_type is not None:
            row["sample_type"] = sample_type

    if archive_group_name is not None:
        row["archive_group"] = archive_group_name
        row["archive_session_name"] = archive_session_name
        row["archive_session_path"] = session.name
        if archive_group_attrs:
            row["calibration_session_uid"] = archive_group_attrs.get(
                "calibration_session_uid"
            )
            for key, value in archive_group_attrs.items():
                row[f"archive_group_{key}"] = value
                if key in PROMOTED_ARCHIVE_GROUP_FIELDS:
                    row[key] = value
    else:
        row["archive_session_path"] = session.name

    row["session_category"] = row.get("category")
    row.update(_session_sample_set_summary(session))
    return row


def list_h5_sessions(file_path: str | Path) -> pd.DataFrame:
    """List H5 session attrs without reading detector frames."""
    path = Path(file_path)
    stat = path.stat()
    return _list_h5_sessions_cached(
        str(path),
        stat.st_mtime_ns,
        stat.st_size,
    ).copy(deep=True)


@lru_cache(maxsize=4)
def _list_h5_sessions_cached(
    file_path: str,
    mtime_ns: int,
    size_bytes: int,
) -> pd.DataFrame:
    _ = mtime_ns
    _ = size_bytes
    path = Path(file_path)
    rows: list[dict[str, Any]] = []
    with h5py.File(path, "r") as h5:
        _version, fmt = _validate_container_format(h5)
        container_attrs = _attrs(h5)
        if fmt == "xrd-session":
            session = h5.get("session")
            if isinstance(session, h5py.Group):
                rows.append(
                    _session_metadata_row(
                        file_path=path,
                        container_attrs=container_attrs,
                        session=session,
                    )
                )
        else:
            for archive_group_name in sorted(h5):
                archive_group = h5[archive_group_name]
                if not isinstance(archive_group, h5py.Group):
                    continue
                archive_group_attrs = _attrs(archive_group)
                for session_name in sorted(archive_group):
                    session = archive_group[session_name]
                    if not isinstance(session, h5py.Group):
                        continue
                    rows.append(
                        _session_metadata_row(
                            file_path=path,
                            container_attrs=container_attrs,
                            session=session,
                            archive_group_name=archive_group_name,
                            archive_group_attrs=archive_group_attrs,
                            archive_session_name=session_name,
                        )
                    )
    return pd.DataFrame(rows)


def filter_h5_sessions(
    file_path: str | Path,
    filters: Sequence[H5SessionFilter | dict[str, Any]] | None = None,
    *,
    session_category: str | list[str] | tuple[str, ...] | set[str] | None = None,
    session_started_at_min: str | pd.Timestamp | None = None,
    max_sessions: int | None = None,
) -> pd.DataFrame:
    """Filter H5 session attrs before frame loading and DataFrame creation."""
    session_df = list_h5_sessions(file_path)
    return filter_h5_session_df(
        session_df,
        filters=filters,
        session_category=session_category,
        session_started_at_min=session_started_at_min,
        max_sessions=max_sessions,
    )


def filter_h5_session_df(
    session_df: pd.DataFrame,
    filters: Sequence[H5SessionFilter | dict[str, Any]] | None = None,
    *,
    session_category: str | list[str] | tuple[str, ...] | set[str] | None = None,
    session_started_at_min: str | pd.Timestamp | None = None,
    max_sessions: int | None = None,
) -> pd.DataFrame:
    """Filter an already loaded H5 session metadata table."""
    session_df = session_df.copy()
    filter_specs = [_coerce_filter(spec) for spec in filters or []]

    if session_category is not None:
        filter_specs.append(
            H5SessionFilter(
                "category",
                op="in",
                values=list(_allowed_values(session_category) or []),
            )
        )
        if "category" in session_df.columns:
            session_df = session_df.assign(
                category=session_df["category"].astype(str).str.upper()
            )
    if session_started_at_min is not None:
        filter_specs.append(
            H5SessionFilter(
                "started_at",
                op="date>=",
                value=session_started_at_min,
            )
        )

    for filter_spec in filter_specs:
        session_df = session_df.loc[_filter_mask(session_df, filter_spec)].copy()
    if max_sessions is not None:
        session_df = session_df.head(max_sessions).copy()
    return session_df.reset_index(drop=True)
