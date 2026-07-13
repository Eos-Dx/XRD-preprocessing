"""Reusable DataFrame filters for XRD product preprocessing."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

from ._compat import BaseEstimator, TransformerMixin
from .filter_ops import build_filter_mask


class ColumnValueFilter(TransformerMixin, BaseEstimator):
    """Reusable row filter based on one DataFrame column."""

    def __init__(
        self,
        column: str,
        *,
        op: str = "in",
        value: Any = None,
        values: Sequence[Any] | None = None,
        lower: Any = None,
        upper: Any = None,
        keep_na: bool = False,
        reset_index: bool = True,
        contains_regex: bool = False,
    ) -> None:
        self.column = column
        self.op = str(op)
        self.value = value
        self.values = list(values) if values is not None else None
        self.lower = lower
        self.upper = upper
        self.keep_na = bool(keep_na)
        self.reset_index = bool(reset_index)
        self.contains_regex = bool(contains_regex)
        self.stats_: dict[str, Any] | None = None

    def fit(self, X: pd.DataFrame, y=None):
        _ = X
        _ = y
        return self

    def _build_mask(self, series: pd.Series) -> pd.Series:
        return build_filter_mask(
            series,
            op=self.op,
            value=self.value,
            values=self.values,
            lower=self.lower,
            upper=self.upper,
            contains_regex=self.contains_regex,
        )

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if self.column not in X.columns:
            raise KeyError(f"Column '{self.column}' not found in DataFrame.")
        out = X.copy()
        mask = self._build_mask(out[self.column])
        if self.keep_na:
            mask = mask | out[self.column].isna()
        filtered = out.loc[mask].copy()
        if self.reset_index:
            filtered.reset_index(drop=True, inplace=True)
        self.stats_ = {
            "filter_type": "column_value",
            "filter_column": self.column,
            "filter_op": self.op,
            "filter_value": self.value,
            "filter_values": self.values,
            "filter_lower": self.lower,
            "filter_upper": self.upper,
            "contains_regex": self.contains_regex,
            "rows_in": int(len(out)),
            "rows_pass": int(np.sum(mask)),
            "rows_fail": int(len(out) - np.sum(mask)),
        }
        return filtered


class MetadataFilter(ColumnValueFilter):
    """Column-value filter for metadata columns."""

    def __init__(
        self,
        column: str,
        *,
        op: str = "in",
        value: Any = None,
        values: Sequence[Any] | None = None,
        lower: Any = None,
        upper: Any = None,
        keep_na: bool = False,
        reset_index: bool = True,
        contains_regex: bool = False,
    ) -> None:
        super().__init__(
            column,
            op=op,
            value=value,
            values=values,
            lower=lower,
            upper=upper,
            keep_na=keep_na,
            reset_index=reset_index,
            contains_regex=contains_regex,
        )

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = super().transform(X)
        self.stats_["filter_type"] = "metadata"
        return out


class PatientFilter(MetadataFilter):
    """Metadata filter for patient/sample selection stages."""


class GroupValueFilter(TransformerMixin, BaseEstimator):
    """Keep all rows from groups where at least one row matches a value filter."""

    def __init__(
        self,
        group_column: str,
        column: str,
        *,
        op: str = "==",
        value: Any = None,
        values: Sequence[Any] | None = None,
        lower: Any = None,
        upper: Any = None,
        reset_index: bool = True,
        contains_regex: bool = False,
    ) -> None:
        self.group_column = group_column
        self.column = column
        self.op = str(op)
        self.value = value
        self.values = list(values) if values is not None else None
        self.lower = lower
        self.upper = upper
        self.reset_index = bool(reset_index)
        self.contains_regex = bool(contains_regex)
        self.stats_: dict[str, Any] | None = None

    def fit(self, X: pd.DataFrame, y=None):
        _ = X
        _ = y
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        missing = [
            column for column in (self.group_column, self.column) if column not in X
        ]
        if missing:
            raise KeyError(f"Missing group-value filter columns: {missing}")
        out = X.copy()
        row_match = build_filter_mask(
            out[self.column],
            op=self.op,
            value=self.value,
            values=self.values,
            lower=self.lower,
            upper=self.upper,
            contains_regex=self.contains_regex,
        )
        valid_groups = set(out.loc[row_match, self.group_column].dropna())
        group_match = out[self.group_column].isin(valid_groups)
        filtered = out.loc[group_match].copy()
        if self.reset_index:
            filtered.reset_index(drop=True, inplace=True)
        self.stats_ = {
            "filter_type": "group_value",
            "group_column": self.group_column,
            "filter_column": self.column,
            "filter_op": self.op,
            "filter_value": self.value,
            "filter_values": self.values,
            "rows_in": int(len(out)),
            "rows_pass": int(group_match.sum()),
            "rows_fail": int(len(out) - group_match.sum()),
            "groups_in": int(out[self.group_column].nunique()),
            "groups_pass": int(filtered[self.group_column].nunique()),
            "matching_rows": int(row_match.sum()),
        }
        return filtered


class SpecimenValidityFilter(TransformerMixin, BaseEstimator):
    """Specimen-level replicate validity filter."""

    def __init__(
        self,
        specimen_column: str = "specimenId",
        *,
        min_measurements_per_specimen: int = 2,
        drop: bool = True,
        reset_index: bool = True,
        validity_column: str = "specimen_valid",
        reason_column: str = "specimen_validity_reason",
    ) -> None:
        self.specimen_column = specimen_column
        self.min_measurements_per_specimen = int(min_measurements_per_specimen)
        self.drop = bool(drop)
        self.reset_index = bool(reset_index)
        self.validity_column = validity_column
        self.reason_column = reason_column
        self.stats_: dict[str, Any] | None = None

    def fit(self, X: pd.DataFrame, y=None):
        _ = X
        _ = y
        return self

    @staticmethod
    def _present(series: pd.Series) -> pd.Series:
        return series.notna() & series.astype(str).str.strip().ne("")

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if self.specimen_column not in X.columns:
            raise KeyError(f"Missing required specimen ID column: {self.specimen_column}")
        if self.min_measurements_per_specimen < 1:
            raise ValueError("min_measurements_per_specimen must be >= 1.")

        out = X.copy()
        specimen = out[self.specimen_column]
        has_specimen = self._present(specimen)
        valid_specimen_frame = out.loc[has_specimen, [self.specimen_column]]
        specimen_counts = valid_specimen_frame.groupby(
            self.specimen_column,
            sort=False,
            dropna=False,
        ).size()
        counts = [
            int(specimen_counts.get(specimen_value, 0))
            for specimen_value in specimen
        ]
        out["specimen_measurement_count"] = counts
        valid = has_specimen & (
            out["specimen_measurement_count"] >= self.min_measurements_per_specimen
        )
        out[self.validity_column] = valid.to_numpy(dtype=bool)
        out[self.reason_column] = "valid"
        out.loc[~has_specimen, self.reason_column] = "missing_specimen_id"
        out.loc[
            has_specimen
            & (out["specimen_measurement_count"] < self.min_measurements_per_specimen),
            self.reason_column,
        ] = "specimen_measurements_below_minimum"
        self.stats_ = {
            "filter_type": "specimen_validity",
            "specimen_column": self.specimen_column,
            "min_measurements_per_specimen": self.min_measurements_per_specimen,
            "rows_in": int(len(out)),
            "rows_pass": int(np.sum(valid)),
            "rows_fail": int(len(out) - np.sum(valid)),
            "specimens_in": int(valid_specimen_frame.drop_duplicates().shape[0]),
            "specimens_pass": int(out.loc[valid, self.specimen_column].nunique()),
        }
        if self.drop:
            out = out.loc[out[self.validity_column]].copy()
            if self.reset_index:
                out.reset_index(drop=True, inplace=True)
        return out


class PatientSpecimenValidityFilter(TransformerMixin, BaseEstimator):
    """Group-level validity filter for clinical patient/specimen replicates."""

    def __init__(
        self,
        patient_column: str = "patientId",
        specimen_column: str = "specimenId",
        *,
        min_measurements_per_specimen: int = 2,
        min_specimens_per_patient: int = 1,
        drop: bool = True,
        reset_index: bool = True,
        validity_column: str = "patient_specimen_valid",
        reason_column: str = "patient_specimen_validity_reason",
    ) -> None:
        self.patient_column = patient_column
        self.specimen_column = specimen_column
        self.min_measurements_per_specimen = int(min_measurements_per_specimen)
        self.min_specimens_per_patient = int(min_specimens_per_patient)
        self.drop = bool(drop)
        self.reset_index = bool(reset_index)
        self.validity_column = validity_column
        self.reason_column = reason_column
        self.stats_: dict[str, Any] | None = None

    def fit(self, X: pd.DataFrame, y=None):
        _ = X
        _ = y
        return self

    @staticmethod
    def _present(series: pd.Series) -> pd.Series:
        return series.notna() & series.astype(str).str.strip().ne("")

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        missing = [
            column
            for column in (self.patient_column, self.specimen_column)
            if column not in X.columns
        ]
        if missing:
            raise KeyError(f"Missing required clinical ID columns: {missing}")
        if self.min_measurements_per_specimen < 1:
            raise ValueError("min_measurements_per_specimen must be >= 1.")
        if self.min_specimens_per_patient < 1:
            raise ValueError("min_specimens_per_patient must be >= 1.")

        out = X.copy()
        patient = out[self.patient_column]
        specimen = out[self.specimen_column]
        has_ids = self._present(patient) & self._present(specimen)

        valid_id_frame = out.loc[has_ids, [self.patient_column, self.specimen_column]]
        specimen_counts = valid_id_frame.groupby(
            [self.patient_column, self.specimen_column],
            sort=False,
            dropna=False,
        ).size()

        counts = [
            int(specimen_counts.get((patient_value, specimen_value), 0))
            for patient_value, specimen_value in zip(patient, specimen, strict=False)
        ]
        out["specimen_measurement_count"] = counts

        specimen_valid = has_ids & (
            out["specimen_measurement_count"] >= self.min_measurements_per_specimen
        )
        valid_specimens = out.loc[
            specimen_valid, [self.patient_column, self.specimen_column]
        ].drop_duplicates()
        patient_specimen_counts = valid_specimens.groupby(
            self.patient_column,
            sort=False,
            dropna=False,
        ).size()
        patient_counts = [
            int(patient_specimen_counts.get(patient_value, 0))
            for patient_value in patient
        ]
        out["patient_valid_specimen_count"] = patient_counts

        valid = specimen_valid & (
            out["patient_valid_specimen_count"] >= self.min_specimens_per_patient
        )
        out[self.validity_column] = valid.to_numpy(dtype=bool)
        out[self.reason_column] = "valid"
        out.loc[~has_ids, self.reason_column] = "missing_patient_or_specimen_id"
        out.loc[
            has_ids
            & (out["specimen_measurement_count"] < self.min_measurements_per_specimen),
            self.reason_column,
        ] = "specimen_measurements_below_minimum"
        out.loc[
            specimen_valid
            & (out["patient_valid_specimen_count"] < self.min_specimens_per_patient),
            self.reason_column,
        ] = "patient_specimens_below_minimum"

        self.stats_ = {
            "filter_type": "patient_specimen_validity",
            "patient_column": self.patient_column,
            "specimen_column": self.specimen_column,
            "min_measurements_per_specimen": self.min_measurements_per_specimen,
            "min_specimens_per_patient": self.min_specimens_per_patient,
            "rows_in": int(len(out)),
            "rows_pass": int(np.sum(valid)),
            "rows_fail": int(len(out) - np.sum(valid)),
            "patients_in": int(patient[has_ids].nunique()),
            "patients_pass": int(out.loc[valid, self.patient_column].nunique()),
            "specimens_in": int(valid_id_frame.drop_duplicates().shape[0]),
            "specimens_pass": int(valid_specimens.shape[0]),
        }
        if self.drop:
            out = out.loc[out[self.validity_column]].copy()
            if self.reset_index:
                out.reset_index(drop=True, inplace=True)
        return out


class RadialProfileValueFilter(TransformerMixin, BaseEstimator):
    """Filter radial profiles by intensity near a target q value."""

    def __init__(
        self,
        *,
        q_value_nm_inv: float,
        threshold: float,
        op: str = ">",
        q_column: str = "q_range",
        profile_column: str = "radial_profile_data",
        pass_column: str = "radial_profile_value_pass",
        value_column: str = "radial_profile_value_at_q",
        nearest_q_column: str = "radial_profile_nearest_q_nm_inv",
        q_delta_column: str = "radial_profile_q_delta_nm_inv",
        max_q_delta_nm_inv: float | None = None,
        drop: bool = True,
        reset_index: bool = True,
    ) -> None:
        self.q_value_nm_inv = float(q_value_nm_inv)
        self.threshold = float(threshold)
        self.op = str(op)
        self.q_column = q_column
        self.profile_column = profile_column
        self.pass_column = pass_column
        self.value_column = value_column
        self.nearest_q_column = nearest_q_column
        self.q_delta_column = q_delta_column
        self.max_q_delta_nm_inv = (
            None if max_q_delta_nm_inv is None else float(max_q_delta_nm_inv)
        )
        self.drop = bool(drop)
        self.reset_index = bool(reset_index)
        self.stats_: dict[str, Any] | None = None

    def fit(self, X: pd.DataFrame, y=None):
        _ = X
        _ = y
        return self

    def _compare(self, values: np.ndarray) -> np.ndarray:
        op = self.op.lower()
        if op in {">", "gt"}:
            return values > self.threshold
        if op in {">=", "ge"}:
            return values >= self.threshold
        if op in {"<", "lt"}:
            return values < self.threshold
        if op in {"<=", "le"}:
            return values <= self.threshold
        raise ValueError(f"Unsupported radial profile value filter op: {self.op}")

    def _nearest_value(self, q_values: Any, profile_values: Any) -> tuple[float, float, float]:
        q = np.asarray(q_values, dtype=float)
        profile = np.asarray(profile_values, dtype=float)
        if q.shape != profile.shape:
            raise ValueError(
                f"Columns '{self.q_column}' and '{self.profile_column}' must have same shape."
            )
        finite = np.isfinite(q) & np.isfinite(profile)
        if not np.any(finite):
            return np.nan, np.nan, np.nan
        q_finite = q[finite]
        profile_finite = profile[finite]
        nearest_index = int(np.argmin(np.abs(q_finite - self.q_value_nm_inv)))
        nearest_q = float(q_finite[nearest_index])
        value = float(profile_finite[nearest_index])
        delta = abs(nearest_q - self.q_value_nm_inv)
        return nearest_q, value, float(delta)

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        missing = [
            column
            for column in (self.q_column, self.profile_column)
            if column not in X.columns
        ]
        if missing:
            raise KeyError(f"Missing required radial profile columns: {missing}")

        out = X.copy()
        nearest_q_values = []
        profile_values = []
        q_delta_values = []
        for q_values, radial_values in zip(
            out[self.q_column],
            out[self.profile_column],
            strict=False,
        ):
            nearest_q, value, delta = self._nearest_value(q_values, radial_values)
            nearest_q_values.append(nearest_q)
            profile_values.append(value)
            q_delta_values.append(delta)

        values = np.asarray(profile_values, dtype=float)
        q_deltas = np.asarray(q_delta_values, dtype=float)
        passed = np.isfinite(values) & self._compare(values)
        if self.max_q_delta_nm_inv is not None:
            passed &= np.isfinite(q_deltas) & (q_deltas <= self.max_q_delta_nm_inv)

        out[self.nearest_q_column] = nearest_q_values
        out[self.value_column] = profile_values
        out[self.q_delta_column] = q_delta_values
        out[self.pass_column] = passed

        failed_ids = (
            out.loc[~out[self.pass_column], "sample_id"].astype(str).tolist()
            if "sample_id" in out.columns
            else []
        )
        finite_values = values[np.isfinite(values)]
        self.stats_ = {
            "filter_type": "radial_profile_value",
            "q_value_nm_inv": self.q_value_nm_inv,
            "threshold": self.threshold,
            "op": self.op,
            "q_column": self.q_column,
            "profile_column": self.profile_column,
            "value_column": self.value_column,
            "max_q_delta_nm_inv": self.max_q_delta_nm_inv,
            "rows_in": int(len(out)),
            "rows_pass": int(np.sum(passed)),
            "rows_fail": int(len(out) - np.sum(passed)),
            "min_value_at_q": (
                float(np.nanmin(finite_values)) if len(finite_values) else np.nan
            ),
            "max_value_at_q": (
                float(np.nanmax(finite_values)) if len(finite_values) else np.nan
            ),
            "failed_ids": failed_ids,
        }
        if self.drop:
            out = out.loc[out[self.pass_column]].copy()
            if self.reset_index:
                out.reset_index(drop=True, inplace=True)
        return out


class SNRFilter(ColumnValueFilter):
    """Column-value filter for scalar SNR in dB."""

    def __init__(
        self,
        snr_column: str = "snr_db",
        min_snr_db: float = 20.0,
        drop: bool = True,
        reset_index: bool = False,
    ) -> None:
        if not drop:
            raise ValueError(
                "SNRFilter is a ColumnValueFilter alias; drop=False is not supported."
            )
        super().__init__(
            snr_column,
            op=">=",
            value=float(min_snr_db),
            keep_na=False,
            reset_index=reset_index,
        )
        self.snr_column = snr_column
        self.min_snr_db = float(min_snr_db)
        self.drop = bool(drop)


def snr_filter_statistics(
    before_df: pd.DataFrame,
    after_df: pd.DataFrame,
    *,
    snr_column: str = "snr_db",
    min_snr_db: float = 20.0,
    id_column: str = "sample_id",
) -> dict[str, Any]:
    """Return SNR filter audit statistics without mutating DataFrames."""
    if snr_column not in before_df.columns:
        raise KeyError(f"Column '{snr_column}' not found in before_df.")
    before_snr = pd.to_numeric(before_df[snr_column], errors="coerce")
    finite = before_snr[np.isfinite(before_snr)]
    failed_ids = []
    if id_column in before_df.columns:
        passed = np.isfinite(before_snr) & (before_snr >= float(min_snr_db))
        failed_ids = before_df.loc[~passed, id_column].astype(str).tolist()
    return {
        "filter_type": "snr",
        "snr_column": snr_column,
        "min_snr_db": float(min_snr_db),
        "rows_in": int(len(before_df)),
        "rows_pass": int(len(after_df)),
        "rows_fail": int(len(before_df) - len(after_df)),
        "min_snr_db_observed": (
            float(np.nanmin(finite)) if len(finite) else np.nan
        ),
        "max_snr_db_observed": (
            float(np.nanmax(finite)) if len(finite) else np.nan
        ),
        "failed_ids": failed_ids,
    }
