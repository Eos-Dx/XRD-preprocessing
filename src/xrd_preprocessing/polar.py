"""Calibrated detector-to-polar projection, independent of any basis fit."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.base import BaseEstimator, TransformerMixin

from .azimuthal import (
    _coerce_integration_mask,
    _perform_azimuthal_integration_with_metadata,
)

AZIMUTH_BOUNDS = (-180.0, 180.0)
POLAR_Q_BOUNDS = (2.0, 23.0)


def _real_array(value):
    if np.iscomplexobj(value):
        raise ValueError("Polar data require real arrays")
    return np.asarray(value, dtype=float)


def _validate_bounds(q_bounds):
    bounds = _real_array(q_bounds)
    if (
        bounds.shape != (2,)
        or not np.isfinite(bounds).all()
        or not (0 <= bounds[0] < bounds[1])
    ):
        raise ValueError("q_bounds must be two finite, increasing, nonnegative values")
    return tuple(map(float, bounds))


@dataclass(frozen=True)
class _PolarPhotonNoise:
    """Conditional independent pixel variances and LUT rows in measured-cell order."""

    split: csr_matrix
    pixel_variance: np.ndarray


def _capture_photon_noise(image, integrator, polar, coverage):
    raw = np.nan_to_num(image.ravel(), nan=0.0, posinf=0.0, neginf=0.0)
    variance = np.maximum(1.0, raw)
    try:
        engine = integrator.engines[polar.method].engine
        if tuple(engine.bins) != coverage.shape[::-1]:
            raise ValueError("Unexpected pyFAI CSR layout for photon propagation")
        # pyFAI stores the split in radial-major order and publishes azimuth-major grids.
        lut = csr_matrix(engine.lut, shape=(coverage.size, raw.size))
    except (AttributeError, KeyError) as exc:
        raise ValueError(
            "Photon propagation requires pyFAI's pixel-splitting CSR"
        ) from exc
    rows = np.arange(coverage.size).reshape(coverage.shape[::-1]).T[coverage]
    split = lut[rows].astype(float)
    if not (
        np.allclose(split @ raw, polar.sum_signal[coverage], atol=1e-4, rtol=5e-6)
        and np.allclose(
            split.power(2) @ variance,
            polar.sum_variance[coverage],
            atol=1e-4,
            rtol=5e-6,
        )
    ):
        raise ValueError(
            "Pixel split does not reproduce pyFAI's Poisson signal and variance"
        )
    variance.flags.writeable = False
    return _PolarPhotonNoise(split, variance)


@dataclass(frozen=True)
class PolarMap:
    """Polar intensities and pyFAI weights; weights > 0 identify measured cells."""

    q: np.ndarray
    azimuth_deg: np.ndarray
    intensity: np.ndarray
    weights: np.ndarray
    q_bounds: tuple[float, float] = POLAR_Q_BOUNDS
    photon_noise: _PolarPhotonNoise | None = None

    @property
    def coverage(self):
        return self.weights > 0


@dataclass
class PolarTransformer(TransformerMixin, BaseEstimator):
    """Append a 90 x 100 polar map without changing the existing profile or QC."""

    q_bounds: tuple[float, float] = POLAR_Q_BOUNDS
    column: str = "measurement_data"
    mask_column: str = "faulty_pixel_mask"
    output_column: str = "polar_map"
    calibration_mode: str = "poni"
    thickness_adjustment: bool = True
    require_thickness_adjustment: bool = True
    thickness_reference_mm: float | None = None
    thickness_reference_column: str | None = "calibrant_thickness_mm"
    sample_thickness_column: str = "sample_thickness_mm"
    propagate_photon_noise: bool = False

    def fit(self, X, y=None):
        _validate_bounds(self.q_bounds)
        return self

    def _project_scan(self, row, q_bounds):
        row = row.copy()
        image = _real_array(row[self.column])
        if image.ndim != 2 or row[self.mask_column] is None:
            raise ValueError(
                "Polar projection requires a detector image and a declared mask"
            )
        row[self.mask_column] = _coerce_integration_mask(
            row[self.mask_column], image.shape
        ).astype(bool) | ~np.isfinite(image)
        row[self.column] = image
        row["interpolation_q_range"] = q_bounds
        row["azimuthal_range"] = AZIMUTH_BOUNDS
        polar, _, metadata = _perform_azimuthal_integration_with_metadata(
            row,
            column=self.column,
            mask_column=self.mask_column,
            npt=100,
            npt_azimuthal=90,
            mode="2D",
            error_model="poisson",
            calibration_mode=self.calibration_mode,
            thickness_adjustment=self.thickness_adjustment,
            require_thickness_adjustment=self.require_thickness_adjustment,
            sample_thickness_column=self.sample_thickness_column,
            thickness_reference_mm=self.thickness_reference_mm,
            thickness_reference_column=self.thickness_reference_column,
            return_polar_result=True,
            include_polar_integrator=self.propagate_photon_noise,
        )
        weights = np.asarray(polar.sum_normalization, dtype=float)
        if not np.array_equal(weights > 0, np.asarray(polar.count) > 0):
            raise ValueError("Polar counts and normalization support disagree")
        arrays = (
            np.asarray(polar.radial, dtype=float).copy(),
            np.asarray(polar.azimuthal, dtype=float).copy(),
            np.where(weights > 0, polar.intensity, np.nan),
            weights.copy(),
        )
        for array in arrays:
            array.flags.writeable = False
        noise = (
            _capture_photon_noise(
                image, metadata["polar_integrator"], polar, weights > 0
            )
            if self.propagate_photon_noise
            else None
        )
        return PolarMap(*arrays, q_bounds=q_bounds, photon_noise=noise)

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        bounds = _validate_bounds(self.q_bounds)
        if self.output_column in X or self.mask_column not in X:
            raise ValueError(
                "Polar output must be new and the standard mask must exist"
            )
        maps = []
        for ix, row in X.iterrows():
            try:
                maps.append(self._project_scan(row, bounds))
            except (ValueError, KeyError) as exc:
                scan = row.get("set_path", ix)
                raise ValueError(
                    f"Polar projection failed for scan {scan}: {exc}"
                ) from exc
        return X.assign(**{self.output_column: maps})
