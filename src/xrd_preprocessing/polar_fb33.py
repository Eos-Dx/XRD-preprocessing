"""Compatibility API for fixed-size FB27/FB33 configs and artifacts."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from .polar import POLAR_Q_BOUNDS, PolarTransformer
from .polar_fb import (
    ANGULAR_BLOCKS,
    RADIAL_BASES,
    _build_basis as _polar_basis,
    _fit_frame,
    _project_profile,
)

Q_BOUNDS = (1.5, 23.0)
FB27_Q_BOUNDS = POLAR_Q_BOUNDS
FB33_CONTRACT = "fb33_measured_sectors_v1"
FB27_CONTRACT = "fb27_measured_sectors_v1"
FB27_RADIAL_BASES = RADIAL_BASES
COEFFICIENT_ORDER = tuple(
    (order, phase, radial) for order, phase in ANGULAR_BLOCKS for radial in range(11)
)
FB27_COEFFICIENT_ORDER = tuple(c for c in COEFFICIENT_ORDER if c[2] < 9)


def _build_basis(q_axis, phi_axis, bounds, count, radial_basis):
    return _polar_basis(
        q_axis,
        phi_axis,
        bounds,
        count,
        radial_basis,
        nominal_azimuth=bounds == FB27_Q_BOUNDS,
    )


def _basis(q_axis, phi_axis):
    return _build_basis(q_axis, phi_axis, Q_BOUNDS, 11, "dirichlet_dc")


@dataclass(frozen=True)
class FB33Frame:
    """One scan's normalized coefficients and its measured-sector weights."""

    q: np.ndarray
    azimuth_deg: np.ndarray
    coefficients: np.ndarray
    weights: np.ndarray
    normalization: str
    scale: float
    condition: float

    @property
    def coverage(self):
        return self.weights > 0

    @property
    def basis(self):
        return _basis(tuple(self.q), tuple(self.azimuth_deg))[0]

    def project_profile(self):
        """Project over measured sectors, not a synthetic full-circle average."""
        return _project_profile(self.basis, self.weights, self.coefficients)


@dataclass(frozen=True)
class FB27Frame:
    """Normalized 27-term coefficients, with an explicit radial basis identity."""

    q: np.ndarray
    azimuth_deg: np.ndarray
    coefficients: np.ndarray
    weights: np.ndarray
    normalization: str
    scale: float
    condition: float
    radial_basis: str

    @property
    def coverage(self):
        return self.weights > 0

    @property
    def basis(self):
        return _build_basis(
            tuple(self.q), tuple(self.azimuth_deg), FB27_Q_BOUNDS, 9, self.radial_basis
        )[0]

    def reconstruct(self):
        """Return the normalized map, leaving unmeasured cells as NaN."""
        return np.where(self.coverage, self.basis @ self.coefficients, np.nan)

    def project_profile(self):
        """Project over measured sectors, not a synthetic full-circle average."""
        return _project_profile(self.basis, self.weights, self.coefficients)


def fit_fb33(intensity, weights, q, azimuth_deg, *, normalization="q7"):
    """Fit the historical 1.5-23 nm^-1 FB33 contract."""
    return FB33Frame(
        *_fit_frame(
            intensity,
            weights,
            q,
            azimuth_deg,
            normalization,
            Q_BOUNDS,
            11,
            "dirichlet_dc",
            nominal_azimuth=False,
        ),
    )


def fit_fb27(
    intensity,
    weights,
    q,
    azimuth_deg,
    *,
    radial_basis="dirichlet_dc",
    normalization="q7",
):
    """Fit the historical 2-23 nm^-1 FB27 contract."""
    if radial_basis not in FB27_RADIAL_BASES:
        raise ValueError(f"FB27 radial_basis must be one of {FB27_RADIAL_BASES}")
    return FB27Frame(
        *_fit_frame(
            intensity,
            weights,
            q,
            azimuth_deg,
            normalization,
            FB27_Q_BOUNDS,
            9,
            radial_basis,
        ),
        radial_basis,
    )


@dataclass
class PolarFB33Transformer(TransformerMixin, BaseEstimator):
    """Compatibility stage for older YAML: use the two separate stages for new work."""

    normalization: str = "q7"
    column: str = "measurement_data"
    mask_column: str = "faulty_pixel_mask"
    output_column: str = "fb33_frame"
    calibration_mode: str = "poni"
    thickness_adjustment: bool = True
    require_thickness_adjustment: bool = True
    thickness_reference_mm: float | None = None
    thickness_reference_column: str | None = "calibrant_thickness_mm"
    sample_thickness_column: str = "sample_thickness_mm"
    _name = "FB33"
    _q_bounds = Q_BOUNDS

    def _fit_polar(self, polar):
        return fit_fb33(
            polar.intensity,
            polar.weights,
            polar.q,
            polar.azimuth_deg,
            normalization=self.normalization,
        )

    def fit(self, X, y=None):
        if self.normalization not in ("q7", "j0"):
            raise ValueError(f"{self._name} normalization must be 'q7' or 'j0'")
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if self.output_column in X or self.mask_column not in X:
            raise ValueError(
                f"{self._name} output must be new and the standard mask must exist"
            )
        projection = PolarTransformer(
            q_bounds=self._q_bounds,
            column=self.column,
            mask_column=self.mask_column,
            calibration_mode=self.calibration_mode,
            thickness_adjustment=self.thickness_adjustment,
            require_thickness_adjustment=self.require_thickness_adjustment,
            thickness_reference_mm=self.thickness_reference_mm,
            thickness_reference_column=self.thickness_reference_column,
            sample_thickness_column=self.sample_thickness_column,
        )
        frames = []
        for ix, row in X.iterrows():
            try:
                frames.append(
                    self._fit_polar(projection._project_scan(row, self._q_bounds))
                )
            except (ValueError, KeyError, np.linalg.LinAlgError) as exc:
                scan = row.get("set_path", ix)
                raise ValueError(f"{self._name} failed for scan {scan}: {exc}") from exc
        return X.assign(**{self.output_column: frames})


@dataclass
class PolarFB27Transformer(PolarFB33Transformer):
    """Compatibility stage for older FB27 configs."""

    output_column: str = "fb27_frame"
    radial_basis: str = "dirichlet_dc"
    _name = "FB27"
    _q_bounds = FB27_Q_BOUNDS

    def fit(self, X, y=None):
        if self.radial_basis not in FB27_RADIAL_BASES:
            raise ValueError(f"FB27 radial_basis must be one of {FB27_RADIAL_BASES}")
        return super().fit(X, y)

    def _fit_polar(self, polar):
        return fit_fb27(
            polar.intensity,
            polar.weights,
            polar.q,
            polar.azimuth_deg,
            radial_basis=self.radial_basis,
            normalization=self.normalization,
        )
