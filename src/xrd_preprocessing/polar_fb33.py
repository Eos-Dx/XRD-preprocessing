"""Opt-in, measured-sector Fourier--Bessel representation of detector frames."""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import pandas as pd
from numpy.polynomial.legendre import leggauss
from scipy.linalg import lstsq
from scipy.special import j1, jn_zeros, jnp_zeros, jv
from sklearn.base import BaseEstimator, TransformerMixin
from threadpoolctl import threadpool_limits

from .azimuthal import (
    _coerce_integration_mask,
    _perform_azimuthal_integration_with_metadata,
)

Q_BOUNDS = (1.5, 23.0)
FB27_Q_BOUNDS = (2.0, 23.0)
AZIMUTH_BOUNDS = (-180.0, 180.0)
Q7_WINDOW = (6.7, 7.1)
J0_WINDOW = (2.0, 23.0)
FB33_CONTRACT = "fb33_measured_sectors_v1"
FB27_CONTRACT = "fb27_measured_sectors_v1"
FB27_RADIAL_BASES = ("dirichlet_dc", "dini")
COEFFICIENT_ORDER = tuple(
    (order, phase, radial)
    for order, phase in ((0, "constant"), (2, "cos"), (2, "sin"))
    for radial in range(11)
)
FB27_COEFFICIENT_ORDER = tuple(c for c in COEFFICIENT_ORDER if c[2] < 9)


def _real_array(value):
    if np.iscomplexobj(value):
        raise ValueError("FB33 requires real arrays")
    return np.asarray(value, dtype=float)


def _uniform_edges(centres, count, bounds, *, atol):
    expected = np.linspace(*bounds, count + 1)
    expected = (expected[:-1] + expected[1:]) / 2
    if centres.shape != (count,) or not np.allclose(
        centres, expected, rtol=0, atol=atol
    ):
        raise ValueError("FB33 requires the canonical 90 x 100 polar grid")
    half_step = (centres[1] - centres[0]) / 2
    return np.r_[centres - half_step, centres[-1] + half_step]


@lru_cache(maxsize=16)
def _build_basis(q_axis, phi_axis, bounds, count, radial_basis):
    # pyFAI extends the upper integration bounds by float32 epsilon.
    edges = _uniform_edges(np.asarray(q_axis), 100, bounds, atol=4e-6)
    phi_edges = _uniform_edges(np.asarray(phi_axis), 90, AZIMUTH_BOUNDS, atol=4e-5)
    if bounds == FB27_Q_BOUNDS:
        # FB27's archived angular basis uses exact nominal edges, not pyFAI's
        # epsilon-expanded upper integration bound.
        phi_edges = np.linspace(*AZIMUTH_BOUNDS, 91)
    phi = np.deg2rad(phi_edges)
    radial_measure = np.diff(edges**2) / 2
    zeros = jnp_zeros if radial_basis == "dini" else jn_zeros
    rho0 = zeros(0, count - 1) / edges[-1]
    primitive = edges[:, None] * j1(edges[:, None] * rho0) / rho0
    j0 = np.column_stack(
        (np.ones(100), np.diff(primitive, axis=0) / radial_measure[:, None])
    )
    rho2 = zeros(2, count) / edges[-1]
    nodes, weights = leggauss(32)
    # For these fixed bins and modes every bin has phase width below 8.
    dq = np.diff(edges) / 2
    q = (edges[:-1] + edges[1:])[:, None] / 2 + dq[:, None] * nodes
    j2 = (
        np.einsum("ij,ijk,j->ik", q, jv(2, q[:, :, None] * rho2), weights)
        * (dq / radial_measure)[:, None]
    )
    mid = (phi[:-1] + phi[1:]) / 2
    attenuation = np.sinc(np.diff(phi) / np.pi)
    b = np.concatenate(
        (
            np.broadcast_to(j0, (90, 100, count)),
            (attenuation * np.cos(2 * mid))[:, None, None] * j2,
            (attenuation * np.sin(2 * mid))[:, None, None] * j2,
        ),
        axis=2,
    )
    b.flags.writeable = False
    edges.flags.writeable = False
    return b, edges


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

    def project_profile(self):
        """Project the normalized reconstruction over measured sectors only."""
        return _project_profile(self.basis, self.weights, self.coefficients)

    def reconstruct(self):
        """Return the normalized map, leaving unmeasured cells as NaN."""
        return np.where(self.coverage, self.basis @ self.coefficients, np.nan)


def _project_profile(basis, weights, coefficients):
    weights = weights / weights.sum(axis=0)
    return np.einsum("aqk,aq,k->q", basis, weights, coefficients)


def fit_fb33(intensity, weights, q, azimuth_deg, *, normalization="q7"):
    """Fit normalized weighted SVD (rcond 1e-8) on positive-support cells only."""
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
        )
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
    """Fit the 2-23 nm^-1 FB27 contract; Dini is opt-in and does not fill masks."""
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


def _fit_frame(
    intensity, weights, q, azimuth_deg, normalization, bounds, count, radial_basis
):
    name = f"FB{3 * count}"
    if normalization not in ("q7", "j0"):
        raise ValueError(f"{name} normalization must be 'q7' or 'j0'")
    y, w, q, phi = map(_real_array, (intensity, weights, q, azimuth_deg))
    if q.shape != (100,) or phi.shape != (90,):
        raise ValueError(f"{name} requires 100 q centres and 90 azimuth centres")
    if y.shape != (90, 100) or w.shape != y.shape:
        raise ValueError(f"{name} intensity and weights must have shape (90, 100)")
    seen = w > 0
    if (
        not np.isfinite(w).all()
        or (w < 0).any()
        or not np.isfinite(y[seen]).all()
        or (seen.sum(axis=0) < 3).any()
    ):
        raise ValueError(
            f"{name} requires finite weights and >=3 measured sectors per q bin"
        )
    b, edges = _build_basis(tuple(q), tuple(phi), bounds, count, radial_basis)
    root = np.sqrt(w[seen] / w.max())
    design = b[seen] * root[:, None]
    scales = np.linalg.norm(design, axis=0)
    if (scales <= 0).any():
        raise ValueError(f"Unobserved {name} basis column")
    with threadpool_limits(limits=1):
        beta, _, rank, singular = lstsq(
            design / scales, y[seen] * root, cond=1e-8, lapack_driver="gelsd"
        )
    if rank != 3 * count:
        raise ValueError(f"{name} requires rank {3 * count}, got {rank}")
    beta /= scales
    if normalization == "q7":
        band = (q >= Q7_WINDOW[0]) & (q <= Q7_WINDOW[1])
        wq = w[:, band]
        profile = np.einsum("aqk,aq,k->q", b[:, band], wq, beta) / wq.sum(axis=0)
        scale = float(np.median(profile))
    else:
        lo = np.maximum(edges[:-1], J0_WINDOW[0])
        hi = np.minimum(edges[1:], J0_WINDOW[1])
        weights_area = np.where(hi > lo, (hi**2 - lo**2) / 2, 0.0)
        scale = float(
            (b[0, :, :count] @ beta[:count]) @ (weights_area / weights_area.sum())
        )
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError(f"Nonpositive or invalid {name} {normalization} scale")
    arrays = q.copy(), phi.copy(), beta / scale, w.copy()
    for array in arrays:
        array.flags.writeable = False
    return (*arrays, normalization, scale, float(singular[0] / singular[-1]))


@dataclass
class PolarFB33Transformer(TransformerMixin, BaseEstimator):
    """Append FB33 frames after standard acquisition and SNR QC.

    Does not change corrected PONI/thickness, overwrite existing profiles,
    recompute eligibility, or silently drop scans.
    """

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

    def _fit_polar(self, polar, weights):
        return fit_fb33(
            polar.intensity,
            weights,
            polar.radial,
            polar.azimuthal,
            normalization=self.normalization,
        )

    def fit(self, X, y=None):
        if self.normalization not in ("q7", "j0"):
            raise ValueError(f"{self._name} normalization must be 'q7' or 'j0'")
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        result = X.copy()
        if self.output_column in result or self.mask_column not in result:
            raise ValueError(
                f"{self._name} output must be new and the standard mask must exist"
            )
        frames = []
        for ix, row in result.iterrows():
            try:
                row = row.copy()
                image = _real_array(row[self.column])
                if image.ndim != 2 or row[self.mask_column] is None:
                    raise ValueError(
                        f"{self._name} requires a detector image and a declared mask"
                    )
                row[self.mask_column] = _coerce_integration_mask(
                    row[self.mask_column], image.shape
                ).astype(bool) | ~np.isfinite(image)
                row[self.column] = image
                row["interpolation_q_range"] = self._q_bounds
                row["azimuthal_range"] = AZIMUTH_BOUNDS
                polar, _, _ = _perform_azimuthal_integration_with_metadata(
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
                )
                weights = np.asarray(polar.sum_normalization, dtype=float)
                if not np.array_equal(weights > 0, np.asarray(polar.count) > 0):
                    raise ValueError("Polar counts and normalization support disagree")
                frames.append(self._fit_polar(polar, weights))
            except (ValueError, KeyError, np.linalg.LinAlgError) as exc:
                scan = row.get("set_path", ix)
                raise ValueError(f"{self._name} failed for scan {scan}: {exc}") from exc
        result[self.output_column] = frames
        return result


@dataclass
class PolarFB27Transformer(PolarFB33Transformer):
    """Opt-in calibrated FB27 stage after standard mask and acquisition QC."""

    output_column: str = "fb27_frame"
    radial_basis: str = "dirichlet_dc"
    _name = "FB27"
    _q_bounds = FB27_Q_BOUNDS

    def fit(self, X, y=None):
        if self.radial_basis not in FB27_RADIAL_BASES:
            raise ValueError(f"FB27 radial_basis must be one of {FB27_RADIAL_BASES}")
        return super().fit(X, y)

    def _fit_polar(self, polar, weights):
        return fit_fb27(
            polar.intensity,
            weights,
            polar.radial,
            polar.azimuthal,
            radial_basis=self.radial_basis,
            normalization=self.normalization,
        )
