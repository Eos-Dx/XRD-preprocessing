"""Active Eos-Dx v0.3 H5 container reader."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import h5py
import numpy as np
import pandas as pd

from ._h5_common import (
    H5SessionFilter,
    _allowed_values,
    _attrs,
    _dataset,
    _decode,
    _first_child_by_prefix,
    _has_valid_sample_thickness,
    _json_dataset,
    _row_matches_filters,
    _scalar_fields,
    _standardize_clinical_ids,
    _text_dataset,
    _validate_clinical_ids,
    _validate_container_format,
)
from ._h5_poni import poni_geometry, poni_geometry_audit_fields
from ._h5_payloads import (
    _first_gfrm_path_from_measurements,
    _gfrm_to_photons_from_raw_file_bytes,
)
from .h5_measurements import list_h5_measurement_sets
from .h5_sessions import (
    _set_category,
    _set_sample_thickness_mm,
    filter_h5_session_df,
    filter_h5_sessions,
)
from .gfrm import gfrm_to_photons


def _fields(group: h5py.Group | h5py.Dataset | None) -> dict[str, Any]:
    if group is None:
        return {}
    output = _attrs(group)
    if isinstance(group, h5py.Group):
        output.update(_scalar_fields(group))
    return output


def _session_detector_catalog(session: h5py.Group) -> dict[int, dict[str, Any]]:
    catalog: dict[int, dict[str, Any]] = {}
    detector_sets = session.get("instrument/detector_sets")
    if not isinstance(detector_sets, h5py.Group):
        return catalog
    for detector_set_name in sorted(detector_sets):
        detector_set = detector_sets[detector_set_name]
        if not isinstance(detector_set, h5py.Group):
            continue
        detectors = detector_set.get("detectors")
        if not isinstance(detectors, h5py.Group):
            continue
        for detector_name in sorted(detectors):
            detector = detectors[detector_name]
            if not isinstance(detector, h5py.Group):
                continue
            fields = {"name": detector_name, **_fields(detector)}
            detector_id = fields.get("detector_id")
            if detector_id is not None:
                catalog[int(detector_id)] = fields
    return catalog


def _set_group_by_index(session: h5py.Group, set_idx: int) -> h5py.Group | None:
    sets = session.get("sets")
    if not isinstance(sets, h5py.Group):
        return None
    group = _first_child_by_prefix(sets, f"set_{set_idx:03d}_")
    return group if isinstance(group, h5py.Group) else None


def _set_measurements(set_group: h5py.Group) -> list[dict[str, Any]]:
    measurements = set_group.get("measurements")
    if not isinstance(measurements, h5py.Group):
        return []
    return [
        {"name": name, **_fields(measurements[name])}
        for name in sorted(measurements)
        if isinstance(measurements[name], h5py.Group)
    ]


def _first_measurement_dataset(
    set_group: h5py.Group,
    dataset_name: str,
) -> np.ndarray | str | None:
    measurements = set_group.get("measurements")
    if not isinstance(measurements, h5py.Group):
        return None
    for measurement_name in sorted(measurements):
        measurement = measurements[measurement_name]
        if dataset_name in measurement and isinstance(
            measurement[dataset_name], h5py.Dataset
        ):
            return _decode(measurement[dataset_name][()])
    return None


def _processing_config_from_set(set_group: h5py.Group) -> dict[str, Any]:
    processing = set_group.get("processing")
    if not isinstance(processing, h5py.Group) or "config" not in processing:
        return {}
    return _json_dataset(processing, "config", default={}) or {}


def _integration_from_set(
    set_group: h5py.Group,
) -> tuple[np.ndarray, np.ndarray] | None:
    integration = set_group.get("integration")
    if not isinstance(integration, h5py.Group):
        return None
    if "q" not in integration or "i" not in integration:
        return None
    return integration["q"][()], integration["i"][()]


def _session_row_base(session_row: dict[str, Any], file_path: Path) -> dict[str, Any]:
    row = dict(session_row)
    row["source_file"] = str(file_path)
    return row


class H5ContainerReader:
    """Read v0.3 H5 session containers into DataFrames."""

    def __init__(
        self,
        path: str | Path,
        *,
        data_preference: str = "gfrm",
        raw_root: str | Path | None = None,
        convert_gfrm: bool = True,
        require_clinical_ids: bool = True,
        drop_missing_sample_thickness: bool = False,
        h5_session_df: pd.DataFrame | None = None,
        h5_filters: Sequence[H5SessionFilter | dict[str, Any]] | None = None,
        max_sessions: int | None = None,
        session_category: str | list[str] | tuple[str, ...] | set[str] | None = None,
        session_started_at_min: str | pd.Timestamp | None = None,
        set_category: str | list[str] | tuple[str, ...] | set[str] | None = None,
        measurement_filters: Sequence[H5SessionFilter | dict[str, Any]] | None = None,
    ) -> None:
        self.path = Path(path)
        self.data_preference = data_preference
        self.raw_root = raw_root
        self.convert_gfrm = convert_gfrm
        self.require_clinical_ids = require_clinical_ids
        self.drop_missing_sample_thickness = drop_missing_sample_thickness
        self.h5_session_df = h5_session_df
        self.h5_filters = h5_filters
        self.max_sessions = max_sessions
        self.session_category = session_category
        self.session_started_at_min = session_started_at_min
        self.set_category = set_category
        self.measurement_filters = measurement_filters

    def read_to_session_df(self) -> pd.DataFrame:
        """Return filtered session metadata without loading detector frames."""
        if self.h5_session_df is None:
            return filter_h5_sessions(
                self.path,
                self.h5_filters,
                session_category=self.session_category,
                session_started_at_min=self.session_started_at_min,
                max_sessions=self.max_sessions,
            )
        return filter_h5_session_df(
            self.h5_session_df,
            self.h5_filters,
            session_category=self.session_category,
            session_started_at_min=self.session_started_at_min,
            max_sessions=self.max_sessions,
        )

    def read_to_serssion_df(self) -> pd.DataFrame:
        """Backward-compatible alias for a common misspelling."""
        return self.read_to_session_df()

    def read_to_measurement_set_df(self) -> pd.DataFrame:
        """Return selected measurement-set metadata without loading frames."""
        return list_h5_measurement_sets(
            self.path,
            session_df=self.read_to_session_df(),
            set_category=self.set_category,
            drop_missing_sample_thickness=self.drop_missing_sample_thickness,
        )

    def read_to_calibration_df(self) -> pd.DataFrame:
        """Read only calibration rows."""
        calibration_df, _ = self._read_rows(wanted="calibration")
        return calibration_df

    def read_to_measurement_df(self) -> pd.DataFrame:
        """Read only non-calibration measurement rows."""
        _, measurement_df = self._read_rows(wanted="measurement")
        return measurement_df

    def read(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Return ``(calibration_df, measurement_df)``."""
        return self._read_rows(wanted="both")

    def _read_rows(self, *, wanted: str) -> tuple[pd.DataFrame, pd.DataFrame]:
        if wanted not in {"both", "calibration", "measurement"}:
            raise ValueError(f"Unsupported read target: {wanted!r}.")
        calibration_rows: list[dict[str, Any]] = []
        measurement_rows: list[dict[str, Any]] = []
        drop_stats: dict[str, int] = {"missing_sample_thickness": 0}
        sessions = self.read_to_session_df().to_dict("records")
        set_allowed = _allowed_values(self.set_category)

        with h5py.File(self.path, "r") as h5:
            _validate_container_format(h5)
            for session_row in sessions:
                session_path = session_row.get("session_path")
                if not isinstance(session_path, str) or session_path not in h5:
                    continue
                session = h5[session_path]
                if not isinstance(session, h5py.Group):
                    continue
                self._append_session_rows(
                    file_path=self.path,
                    session=session,
                    session_meta=_session_row_base(session_row, self.path),
                    set_allowed=set_allowed,
                    wanted=wanted,
                    calibration_rows=calibration_rows,
                    measurement_rows=measurement_rows,
                    drop_stats=drop_stats,
                )

        calibration_df = pd.DataFrame(calibration_rows)
        measurement_df = pd.DataFrame(measurement_rows)
        measurement_df.attrs["dropped_missing_sample_thickness"] = drop_stats[
            "missing_sample_thickness"
        ]
        if self.require_clinical_ids and not measurement_df.empty:
            _validate_clinical_ids(measurement_df, frame_name="measurement_df")
        return calibration_df, measurement_df

    def _append_session_rows(
        self,
        *,
        file_path: Path,
        session: h5py.Group,
        session_meta: dict[str, Any],
        set_allowed: set[str] | None,
        wanted: str,
        calibration_rows: list[dict[str, Any]],
        measurement_rows: list[dict[str, Any]],
        drop_stats: dict[str, int],
    ) -> None:
        sets = session.get("sets")
        if not isinstance(sets, h5py.Group):
            return
        detector_catalog = _session_detector_catalog(session)
        for set_name in sorted(sets):
            set_group = sets[set_name]
            if not isinstance(set_group, h5py.Group):
                continue
            category = _set_category(set_group)
            if set_allowed is not None and category not in set_allowed:
                continue
            if wanted == "calibration" and category != "CALIBRATION":
                continue
            if wanted == "measurement" and category == "CALIBRATION":
                continue
            row = self._metadata_row_for_set(
                file_path=file_path,
                session_meta=session_meta,
                set_name=set_name,
                set_group=set_group,
                category=category,
            )
            if not _row_matches_filters(row, self.measurement_filters):
                continue
            if (
                self.drop_missing_sample_thickness
                and category != "CALIBRATION"
                and not _has_valid_sample_thickness(row)
            ):
                drop_stats["missing_sample_thickness"] = (
                    drop_stats.get("missing_sample_thickness", 0) + 1
                )
                continue
            self._load_frame_payload(
                row=row,
                file_path=file_path,
                set_group=set_group,
                detector_catalog=detector_catalog,
            )
            if category == "CALIBRATION":
                row["cal_name"] = set_name
                calibration_rows.append(row)
            else:
                measurement_rows.append(row)

    def _metadata_row_for_set(
        self,
        *,
        file_path: Path,
        session_meta: dict[str, Any],
        set_name: str,
        set_group: h5py.Group,
        category: str,
    ) -> dict[str, Any]:
        row = {
            **session_meta,
            "source_file": str(file_path),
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
        row["sample_thickness_mm"] = _set_sample_thickness_mm(set_group)
        poni_text = _text_dataset(set_group, "artifacts/poni")
        row.update(poni_geometry_audit_fields(poni_text))
        if poni_text is not None:
            row["ponifile"] = poni_text
            geometry = poni_geometry(poni_text)
            row["poni_q_min_nm_inv"] = geometry.q_min_nm_inv
            row["poni_q_max_nm_inv"] = geometry.q_max_nm_inv
            row["poni_calculated_distance_m"] = geometry.calculated_distance_m
        return row

    def _load_frame_payload(
        self,
        *,
        row: dict[str, Any],
        file_path: Path,
        set_group: h5py.Group,
        detector_catalog: dict[int, dict[str, Any]],
    ) -> None:
        measurements = _set_measurements(set_group)
        detector_measurements = []
        for measurement in measurements:
            detector_id = measurement.get("detector_id")
            detector = detector_catalog.get(int(detector_id)) if detector_id else {}
            detector_measurements.append({**measurement, **detector})

        raw_data = _dataset(set_group, "raw/data")
        processed_data = _dataset(set_group, "processed/data")
        normalized_preference = self.data_preference.lower()
        if normalized_preference == "gfrm":
            measurement_data, gfrm_metadata = self._load_gfrm_data(
                file_path=file_path,
                set_group=set_group,
                measurements=measurements,
            )
            row["measurement_data_source"] = (
                "embedded_raw_file_gfrm_to_photons"
                if gfrm_metadata.get("embedded_raw_file")
                else "gfrm_to_photons"
            )
            row["gfrm_path"] = gfrm_metadata.get("source_path")
            row["gfrm_data"] = measurement_data
            row["gfrm_conversion_metadata"] = gfrm_metadata
        elif normalized_preference in {"raw", "container_raw", "fabio"}:
            measurement_data = raw_data
            if measurement_data is None:
                measurement_data = _first_measurement_dataset(set_group, "data")
            if measurement_data is None:
                raise ValueError(
                    f"Missing container raw data for set '{row['set_name']}'."
                )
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
        integration = _integration_from_set(set_group)
        if integration is not None:
            row["q_range"], row["radial_profile_data"] = integration
        sigma = _dataset(set_group, "integration/sigma")
        if sigma is not None:
            row["radial_profile_sigma"] = sigma
        row["metadata"] = _json_dataset(set_group, "metadata", default={})
        row["processing_config"] = _processing_config_from_set(set_group)
        row["detector_measurements"] = detector_measurements

    def _load_gfrm_data(
        self,
        *,
        file_path: Path,
        set_group: h5py.Group,
        measurements: list[dict[str, Any]],
    ) -> tuple[np.ndarray, dict[str, Any]]:
        if not self.convert_gfrm:
            raise ValueError("Product h5_to_df requires convert_gfrm=True.")
        gfrm_path = _first_gfrm_path_from_measurements(
            measurements,
            container_path=file_path,
            raw_root=self.raw_root,
        )
        if gfrm_path is not None:
            photons, metadata = gfrm_to_photons(gfrm_path)
            metadata.update({"source_path": str(gfrm_path)})
            return photons, metadata

        source_path = measurements[0].get("file_path") if measurements else None
        raw_file = _first_measurement_dataset(set_group, "raw_file")
        embedded = _gfrm_to_photons_from_raw_file_bytes(
            raw_file,
            str(source_path) if source_path is not None else None,
        )
        if embedded is None:
            raise FileNotFoundError(
                f"Missing required RAW GFRM artifact for container set "
                f"'{set_group.name}'."
            )
        return embedded


def h5_to_df(
    file_path: str | Path,
    *,
    data_preference: str = "gfrm",
    raw_root: str | Path | None = None,
    convert_gfrm: bool = True,
    require_clinical_ids: bool = True,
    drop_missing_sample_thickness: bool = False,
    h5_session_df: pd.DataFrame | None = None,
    h5_filters: Sequence[H5SessionFilter | dict[str, Any]] | None = None,
    max_sessions: int | None = None,
    session_category: str | list[str] | tuple[str, ...] | set[str] | None = None,
    session_started_at_min: str | pd.Timestamp | None = None,
    set_category: str | list[str] | tuple[str, ...] | set[str] | None = None,
    measurement_filters: Sequence[H5SessionFilter | dict[str, Any]] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read Eos-Dx container v0.3 into xrd-analysis-style DataFrames."""
    return H5ContainerReader(
        file_path,
        data_preference=data_preference,
        raw_root=raw_root,
        convert_gfrm=convert_gfrm,
        require_clinical_ids=require_clinical_ids,
        drop_missing_sample_thickness=drop_missing_sample_thickness,
        h5_session_df=h5_session_df,
        h5_filters=h5_filters,
        max_sessions=max_sessions,
        session_category=session_category,
        session_started_at_min=session_started_at_min,
        set_category=set_category,
        measurement_filters=measurement_filters,
    ).read()
