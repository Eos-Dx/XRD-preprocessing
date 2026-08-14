"""H5 measurement-set inventory and filter-stage audit helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import h5py
import pandas as pd

from ._h5_common import (
    H5SessionFilter,
    _allowed_values,
    _attrs,
    _coerce_filter,
    _filter_mask,
    _scalar_fields,
    _standardize_clinical_ids,
    _text_dataset,
)
from ._h5_poni import poni_geometry, poni_geometry_audit_fields
from .h5_sessions import (
    _set_category,
    _set_sample_thickness_mm,
    filter_h5_session_df,
    filter_h5_sessions,
    list_h5_sessions,
)


def list_h5_measurement_stage_sets(
    file_path: str | Path,
    *,
    stage_filters: dict[str, Sequence[H5SessionFilter | dict[str, Any]]],
    session_df: pd.DataFrame | None = None,
    session_category: str | list[str] | tuple[str, ...] | set[str] | None = "SAMPLE",
    set_category: str | list[str] | tuple[str, ...] | set[str] | None = "SAMPLE",
    max_sessions_by_stage: dict[str, int | None] | None = None,
) -> dict[str, pd.DataFrame]:
    """List measurement metadata once, then split it into filter stages."""
    if session_df is None:
        session_df = list_h5_sessions(file_path)
    base_sessions = filter_h5_session_df(session_df, session_category=session_category)
    all_sets = list_h5_measurement_sets(
        file_path,
        session_df=base_sessions,
        set_category=set_category,
    )
    max_sessions_by_stage = max_sessions_by_stage or {}
    frames: dict[str, pd.DataFrame] = {}
    for stage_name, filters in stage_filters.items():
        stage_sessions = filter_h5_session_df(
            base_sessions,
            filters=filters,
            max_sessions=max_sessions_by_stage.get(stage_name),
        )
        if (
            "session_path" not in stage_sessions.columns
            or "session_path" not in all_sets
        ):
            frames[stage_name] = all_sets.iloc[0:0].copy()
            continue
        paths = set(stage_sessions["session_path"].astype(str))
        frames[stage_name] = all_sets.loc[
            all_sets["session_path"].astype(str).isin(paths)
        ].copy()
    return frames


def list_h5_measurement_sets(
    file_path: str | Path,
    *,
    session_df: pd.DataFrame | None = None,
    session_filters: Sequence[H5SessionFilter | dict[str, Any]] | None = None,
    session_category: str | list[str] | tuple[str, ...] | set[str] | None = None,
    session_started_at_min: str | pd.Timestamp | None = None,
    set_category: str | list[str] | tuple[str, ...] | set[str] | None = "SAMPLE",
    drop_missing_sample_thickness: bool = False,
    max_sessions: int | None = None,
) -> pd.DataFrame:
    """List measurement-set metadata without reading detector frames."""
    path = Path(file_path)
    if session_df is None:
        session_df = filter_h5_sessions(
            path,
            filters=session_filters,
            session_category=session_category,
            session_started_at_min=session_started_at_min,
            max_sessions=max_sessions,
        )
    elif max_sessions is not None:
        session_df = session_df.head(max_sessions).copy()

    rows: list[dict[str, Any]] = []
    set_allowed = _allowed_values(set_category)
    with h5py.File(path, "r") as h5:
        for _, session_row in session_df.iterrows():
            session_path = session_row.get("session_path")
            if not isinstance(session_path, str) or session_path not in h5:
                continue
            session = h5[session_path]
            if not isinstance(session, h5py.Group):
                continue
            sets = session.get("sets")
            if not isinstance(sets, h5py.Group):
                continue

            session_meta = session_row.to_dict()
            for set_name in sorted(sets):
                set_group = sets[set_name]
                if not isinstance(set_group, h5py.Group):
                    continue
                category = _set_category(set_group)
                if not _matches_set_category(category, set_allowed):
                    continue
                row = {
                    **session_meta,
                    "id": set_name,
                    "meas_name": set_name,
                    "set_name": set_name,
                    "set_path": set_group.name,
                    "measurement_type_category": category,
                    **_attrs(set_group),
                }
                acquisition = set_group.get("acquisition")
                if isinstance(acquisition, h5py.Group):
                    row.update(_scalar_fields(acquisition))
                _standardize_clinical_ids(row)

                sample_thickness = _set_sample_thickness_mm(set_group)
                row["sample_thickness_mm"] = sample_thickness
                if drop_missing_sample_thickness and sample_thickness is None:
                    continue

                poni_text = _text_dataset(set_group, "artifacts/poni")
                row.update(poni_geometry_audit_fields(poni_text))
                if poni_text is not None:
                    row["ponifile"] = poni_text
                    geometry = poni_geometry(poni_text)
                    row["poni_q_min_nm_inv"] = geometry.q_min_nm_inv
                    row["poni_q_max_nm_inv"] = geometry.q_max_nm_inv
                    row["poni_calculated_distance_m"] = geometry.calculated_distance_m
                rows.append(row)
    return pd.DataFrame(rows)


def filter_h5_measurement_sets(
    file_path: str | Path,
    session_filters: Sequence[H5SessionFilter | dict[str, Any]] | None = None,
    *,
    measurement_filters: Sequence[H5SessionFilter | dict[str, Any]] | None = None,
    session_category: str | list[str] | tuple[str, ...] | set[str] | None = None,
    session_started_at_min: str | pd.Timestamp | None = None,
    set_category: str | list[str] | tuple[str, ...] | set[str] | None = "SAMPLE",
    drop_missing_sample_thickness: bool = False,
    max_sessions: int | None = None,
) -> pd.DataFrame:
    """Filter H5 metadata and return one row per passing measurement set."""
    measurement_df = list_h5_measurement_sets(
        file_path,
        session_filters=session_filters,
        session_category=session_category,
        session_started_at_min=session_started_at_min,
        set_category=set_category,
        drop_missing_sample_thickness=drop_missing_sample_thickness,
        max_sessions=max_sessions,
    )
    for filter_spec in (_coerce_filter(spec) for spec in measurement_filters or []):
        measurement_df = measurement_df.loc[
            _filter_mask(measurement_df, filter_spec)
        ].copy()
    return measurement_df.reset_index(drop=True)


def h5_measurement_set_counts(
    df: pd.DataFrame,
    *,
    diagnosis_column: str = "specimen_status",
) -> dict[str, Any]:
    """Count measurement-set rows, patients, specimens, and diagnosis values."""
    diagnosis = (
        df[diagnosis_column].fillna("NA").astype(str).str.strip().str.upper()
        if diagnosis_column in df.columns
        else pd.Series([], dtype="object")
    )
    diagnosis = diagnosis.replace("", "NA")
    return {
        "measurements": int(len(df)),
        "patients": int(df["patientId"].nunique()) if "patientId" in df else 0,
        "specimens": int(df["specimenId"].nunique()) if "specimenId" in df else 0,
        "diagnosis_variants": int(diagnosis.nunique()),
        "diagnosis_counts": diagnosis.value_counts().to_dict(),
    }


def h5_filter_statistics(
    before_df: pd.DataFrame,
    after_df: pd.DataFrame,
    *,
    diagnosis_column: str = "specimen_status",
) -> dict[str, Any]:
    """Return before/after measurement-set counts for one H5 filter step."""
    before = h5_measurement_set_counts(before_df, diagnosis_column=diagnosis_column)
    after = h5_measurement_set_counts(after_df, diagnosis_column=diagnosis_column)
    return {
        "before": before,
        "after": after,
        "dropped": {
            key: before[key] - after[key]
            for key in ("measurements", "patients", "specimens", "diagnosis_variants")
        },
    }


def _matches_set_category(category: str, allowed: set[str] | None) -> bool:
    return allowed is None or category in allowed
