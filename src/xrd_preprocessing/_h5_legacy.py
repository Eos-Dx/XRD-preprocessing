"""Private compatibility helpers for the retired container-library reader path."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import h5py
import pandas as pd

from ._h5_common import (
    H5SessionFilter,
    _allowed_values,
    _has_valid_sample_thickness,
    _matches_allowed,
    _matches_min_timestamp,
    _row_matches_filters,
    _set_index,
    _standardize_clinical_ids,
)
from ._h5_payloads import (
    _first_gfrm_path_from_measurements,
    _gfrm_to_photons_from_embedded_raw_file,
    _json_set_dataset_from_file,
    _open_container_reader,
    _set_dataset_from_file,
)
from ._h5_poni import poni_geometry_audit_fields
from .gfrm import gfrm_to_photons
from .h5_sessions import filter_h5_session_df, filter_h5_sessions


def _archive_sessions(
    file_path: Path,
    *,
    h5_filters: Sequence[H5SessionFilter | dict[str, Any]] | None,
    h5_session_df: pd.DataFrame | None,
    session_category: str | list[str] | tuple[str, ...] | set[str] | None,
    session_started_at_min: str | pd.Timestamp | None,
    max_sessions: int | None,
) -> list[dict[str, Any]]:
    if h5_session_df is not None:
        return filter_h5_session_df(
            h5_session_df,
            h5_filters,
            session_category=session_category,
            session_started_at_min=session_started_at_min,
            max_sessions=max_sessions,
        ).to_dict("records")
    return filter_h5_sessions(
        file_path,
        h5_filters,
        session_category=session_category,
        session_started_at_min=session_started_at_min,
        max_sessions=max_sessions,
    ).to_dict("records")


def _copy_archive_session_to_file(
    archive_path: Path,
    session_path: str,
    target_path: Path,
) -> None:
    with h5py.File(archive_path, "r") as source, h5py.File(target_path, "w") as target:
        session = source[session_path]
        source.copy(session, target, name="session")
        for key, value in session.attrs.items():
            target.attrs[key] = value


def _rows_from_container_reader(
    file_path: Path,
    *,
    data_preference: str,
    raw_root: str | Path | None,
    convert_gfrm: bool,
    session_started_at_min: str | pd.Timestamp | None,
    set_category: str | list[str] | tuple[str, ...] | set[str] | None,
    measurement_filters: Sequence[H5SessionFilter | dict[str, Any]] | None = None,
    archive_meta: dict[str, Any] | None = None,
    drop_missing_sample_thickness: bool = False,
    drop_stats: dict[str, int] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Read rows through the legacy eosdx-container interface for compatibility."""
    container = _open_container_reader(file_path)
    session_meta = container.session_meta()
    if not _matches_min_timestamp(
        session_meta.get("started_at"),
        session_started_at_min,
    ):
        return [], []
    detector_catalog = {
        int(detector["detector_id"]): detector
        for detector in container.detectors()
        if "detector_id" in detector
    }
    set_allowed = _allowed_values(set_category)
    calibration_rows: list[dict[str, Any]] = []
    measurement_rows: list[dict[str, Any]] = []

    for set_info in container.sets():
        set_name = set_info["name"]
        set_idx = _set_index(set_name)
        measurement_type_category = set_info.get("measurement_type_category")
        if not _matches_allowed(measurement_type_category, set_allowed):
            continue
        row = {
            "source_file": str(file_path),
            "id": set_name,
            "meas_name": set_name,
            "set_name": set_name,
            **session_meta,
            **{key: value for key, value in set_info.items() if key != "name"},
        }
        if archive_meta:
            row.update(archive_meta)
        acquisition = set_info.get("acquisition")
        if isinstance(acquisition, dict):
            row.update(acquisition)
        _standardize_clinical_ids(row)
        if not _row_matches_filters(row, measurement_filters):
            continue

        category = str(measurement_type_category or row.get("category") or "").upper()
        if (
            drop_missing_sample_thickness
            and category != "CALIBRATION"
            and not _has_valid_sample_thickness(row)
        ):
            if drop_stats is not None:
                drop_stats["missing_sample_thickness"] = (
                    drop_stats.get("missing_sample_thickness", 0) + 1
                )
            continue

        measurements = container.measurements(set_idx)
        detector_measurements = []
        for measurement in measurements:
            detector_id = measurement.get("detector_id")
            detector = detector_catalog.get(int(detector_id)) if detector_id else {}
            detector_measurements.append({**measurement, **detector})
        raw_data = container.raw(set_idx)
        processed_data = container.processed(set_idx)

        normalized_preference = data_preference.lower()
        if normalized_preference == "gfrm":
            if not convert_gfrm:
                raise ValueError("Product h5_to_df requires convert_gfrm=True.")
            gfrm_path = _first_gfrm_path_from_measurements(
                measurements,
                container_path=file_path,
                raw_root=raw_root,
            )
            if gfrm_path is not None:
                measurement_data, gfrm_metadata = gfrm_to_photons(gfrm_path)
                row["measurement_data_source"] = "gfrm_to_photons"
                row["gfrm_path"] = str(gfrm_path)
            else:
                source_path = measurements[0].get("file_path") if measurements else None
                embedded = _gfrm_to_photons_from_embedded_raw_file(
                    file_path,
                    set_idx,
                    str(source_path) if source_path is not None else None,
                )
                if embedded is not None:
                    measurement_data, gfrm_metadata = embedded
                    row["measurement_data_source"] = "embedded_raw_file_gfrm_to_photons"
                    row["gfrm_path"] = source_path
                else:
                    measurement_data = None
                    gfrm_metadata = None
            if measurement_data is None or gfrm_metadata is None:
                raise FileNotFoundError(
                    f"Missing required RAW GFRM artifact for container set "
                    f"'{set_name}'."
                )
            row["gfrm_data"] = measurement_data
            row["gfrm_conversion_metadata"] = gfrm_metadata
        elif normalized_preference in {"raw", "container_raw", "fabio"}:
            measurement_data = raw_data
            if measurement_data is None and measurements:
                detector_id = int(measurements[0]["detector_id"])
                measurement_data = container.frame(set_idx, detector_id)
            if measurement_data is None:
                raise ValueError(f"Missing container raw data for set '{set_name}'.")
            row["measurement_data_source"] = "container_raw_data"
            row["gfrm_path"] = (
                measurements[0].get("file_path") if measurements else None
            )
            row["gfrm_conversion_metadata"] = {
                "source": "container raw/data",
                "decoder": "container backfill Fabio decode",
            }
        else:
            raise ValueError(
                "data_preference must be one of: 'gfrm', 'raw', "
                "'container_raw', 'fabio'."
            )

        row["measurement_data"] = measurement_data
        row["raw_data"] = raw_data
        row["processed_data"] = processed_data
        integration = container.integration(set_idx)
        if integration is not None:
            row["q_range"], row["radial_profile_data"] = integration
        sigma = _set_dataset_from_file(file_path, set_idx, "integration/sigma")
        if sigma is not None:
            row["radial_profile_sigma"] = sigma
        poni_text = _set_dataset_from_file(file_path, set_idx, "artifacts/poni")
        row.update(poni_geometry_audit_fields(str(poni_text) if poni_text else None))
        if poni_text is not None:
            row["ponifile"] = poni_text
        row["metadata"] = _json_set_dataset_from_file(
            file_path,
            set_idx,
            "metadata",
            default={},
        )
        row["processing_config"] = container.processing_config(set_idx) or {}
        row["detector_measurements"] = detector_measurements
        if category == "CALIBRATION":
            row["cal_name"] = set_name
            calibration_rows.append(row)
        else:
            measurement_rows.append(row)
    return calibration_rows, measurement_rows
