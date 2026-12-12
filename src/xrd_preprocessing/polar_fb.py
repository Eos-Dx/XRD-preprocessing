"""Measured-sector Fourier--Bessel fits of calibrated polar maps."""

from dataclasses import dataclass, replace
from functools import lru_cache
from numbers import Integral

import numpy as np
import pandas as pd
from numpy.polynomial.legendre import leggauss
from scipy.linalg import lstsq
from scipy.special import j1, jn_zeros, jnp_zeros, jv
from sklearn.base import BaseEstimator, TransformerMixin
from threadpoolctl import threadpool_limits

from .polar import AZIMUTH_BOUNDS, PolarMap, _real_array, _validate_bounds

Q7_WINDOW = (6.7, 7.1)
J0_WINDOW = (2.0, 23.0)
RADIAL_BASES = ("dirichlet_dc", "dini")
ANGULAR_BLOCKS = ((0, "constant"), (2, "cos"), (2, "sin"))


def _validate_fit_options(n_coefficients, radial_basis, normalization):
    if (
        isinstance(n_coefficients, bool)
        or not isinstance(n_coefficients, Integral)
        or not 3 <= n_coefficients <= 300
        or n_coefficients % 3
    ):
        raise ValueError(
            "n_coefficients must be an integer multiple of 3 from 3 to 300"
        )
    if radial_basis not in RADIAL_BASES:
        raise ValueError(f"radial_basis must be one of {RADIAL_BASES}")
    if normalization not in ("q7", "j0"):
        raise ValueError("normalization must be 'q7' or 'j0'")


def _uniform_edges(centres, count, bounds, *, atol):
    expected = np.linspace(*bounds, count + 1)
    expected = (expected[:-1] + expected[1:]) / 2
    if centres.shape != (count,) or not np.allclose(
        centres, expected, rtol=0, atol=atol
    ):
        raise ValueError("FB requires a uniform 90 x 100 polar grid")
    half_step = (centres[1] - centres[0]) / 2
    return np.r_[centres - half_step, centres[-1] + half_step]


@lru_cache(maxsize=16)
def _build_basis(
    q_axis,
    phi_axis,
    bounds,
    count,
    radial_basis,
    *,
    nominal_azimuth=True,
    handoff_arithmetic=False,
):
    # pyFAI extends the upper integration bounds by float32 epsilon.
    edges = _uniform_edges(np.asarray(q_axis), 100, bounds, atol=4e-6)
    phi_edges = _uniform_edges(np.asarray(phi_axis), 90, AZIMUTH_BOUNDS, atol=4e-5)
    if nominal_azimuth:
        # Do not let pyFAI's upper-endpoint epsilon change the angular basis.
        phi_edges = np.linspace(*AZIMUTH_BOUNDS, 91)
    phi = np.deg2rad(phi_edges)
    radial_measure = np.diff(edges**2) / 2
    zeros = jnp_zeros if radial_basis == "dini" else jn_zeros
    rho0 = zeros(0, count - 1) / edges[-1] if count > 1 else np.empty(0)
    primitive = edges[:, None] * j1(edges[:, None] * rho0) / rho0
    j0 = np.column_stack(
        (np.ones(100), np.diff(primitive, axis=0) / radial_measure[:, None])
    )
    rho2 = zeros(2, count) / edges[-1]
    nodes, weights = leggauss(32)
    # At most 100 roots on 100 uniform bins keep each bin's phase width small.
    dq = np.diff(edges) / 2
    if handoff_arithmetic:
        # Preserve the handoff's DC integral and per-bin quadrature reduction.
        # Algebraic simplifications can change a decision at an exact score tie.
        j0[:, 0] = np.diff(edges) * (edges[1:] / 2 + edges[:-1] / 2) / radial_measure
        x = (edges[:-1] + dq)[:, None] + dq[:, None] * nodes
        values = (weights * x)[:, None, :] * jv(2, x[:, None, :] * rho2[None, :, None])
        j2 = (dq[:, None] * values.sum(axis=2)) / radial_measure[:, None]
    else:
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
    if handoff_arithmetic:
        b = np.asfortranarray(b.reshape(-1, 27)).reshape(b.shape)
    b.flags.writeable = False
    edges.flags.writeable = False
    return b, edges


@dataclass(frozen=True)
class PolarFBFrame:
    """One normalized FB fit, with its grid, basis identity and coverage."""

    q: np.ndarray
    azimuth_deg: np.ndarray
    coefficients: np.ndarray
    weights: np.ndarray
    normalization: str
    scale: float
    condition: float
    q_bounds: tuple[float, float]
    radial_basis: str
    photon_covariance: np.ndarray | None = None
    handoff_profile: np.ndarray | None = None

    @property
    def coverage(self):
        return self.weights > 0

    @property
    def n_coefficients(self):
        return self.coefficients.size

    @property
    def coefficient_order(self):
        return tuple(
            (m, phase, k)
            for m, phase in ANGULAR_BLOCKS
            for k in range(self.n_coefficients // 3)
        )

    @property
    def basis(self):
        return _build_basis(
            tuple(self.q),
            tuple(self.azimuth_deg),
            self.q_bounds,
            self.n_coefficients // 3,
            self.radial_basis,
            handoff_arithmetic=self.handoff_profile is not None,
        )[0]

    def project_profile(self):
        """Project the normalized reconstruction over measured sectors only."""
        if self.handoff_profile is not None:
            return self.handoff_profile.copy()
        return _project_profile(self.basis, self.weights, self.coefficients)

    def profile_photon_variance(self):
        """Marginal photon variance of each normalized measured-sector q value."""
        if self.photon_covariance is None:
            raise ValueError("Missing propagated photon covariance")
        rows = _profile_rows(self.basis, self.weights)
        return np.einsum("qk,kl,ql->q", rows, self.photon_covariance, rows)

    def reconstruct(self):
        """Return the normalized map, leaving unmeasured cells as NaN."""
        return np.where(self.coverage, self.basis @ self.coefficients, np.nan)


def _project_profile(basis, weights, coefficients):
    weights = weights / weights.sum(axis=0)
    return np.einsum("aqk,aq,k->q", basis, weights, coefficients)


def _profile_rows(basis, weights):
    return np.einsum("aqk,aq->qk", basis, weights / weights.sum(axis=0))


def _annular_weights(edges):
    lo = np.maximum(edges[:-1], J0_WINDOW[0])
    hi = np.minimum(edges[1:], J0_WINDOW[1])
    return np.where(hi > lo, (hi**2 - lo**2) / 2, 0.0)


def _propagate_photon_covariance(frame, noise):
    try:
        from robustness_protocol.adapters import xrd_fb_weighting as photon
    except ImportError as exc:
        raise ImportError(
            "Photon propagation requires the shared robustness_protocol package"
        ) from exc

    seen = frame.coverage
    weights = frame.weights[seen]
    count = frame.n_coefficients // 3
    basis, edges = _build_basis(
        tuple(frame.q),
        tuple(frame.azimuth_deg),
        frame.q_bounds,
        count,
        frame.radial_basis,
    )
    beta = frame.coefficients * frame.scale
    with threadpool_limits(limits=1):
        operator = photon.photon_fit_operator(basis[seen], weights, rcond=1e-8)
        if frame.normalization == "q7":
            band = (frame.q >= Q7_WINDOW[0]) & (frame.q <= Q7_WINDOW[1])
            rows = _profile_rows(basis[:, band], frame.weights[:, band])
            order = np.argsort(rows @ beta, kind="stable")
            anchor_row = rows[order[(len(order) - 1) // 2 : len(order) // 2 + 1]].mean(
                axis=0
            )
        else:
            area = _annular_weights(edges)
            anchor_row = np.zeros_like(beta)
            anchor_row[:count] = (area / area.sum()) @ basis[0, :, :count]
        _, jac = photon.ratio_rows(np.eye(len(beta)), beta, frame.scale, anchor_row)
        cov = photon.photon_fit_covariance(
            jac @ operator, weights, noise.split, noise.pixel_variance
        )
    if not np.isfinite(cov).all():
        raise ValueError("Invalid propagated coefficient covariance")
    cov.flags.writeable = False
    return cov


def fit_polar_fb(
    polar: PolarMap,
    *,
    n_coefficients: int,
    radial_basis="dirichlet_dc",
    normalization="q7",
    handoff_arithmetic=False,
) -> PolarFBFrame:
    """Fit three equally sized angular blocks on measured cells only."""
    _validate_fit_options(n_coefficients, radial_basis, normalization)
    if not isinstance(polar, PolarMap):
        raise ValueError("Polar FB requires a PolarMap input")
    bounds = _validate_bounds(polar.q_bounds)
    if handoff_arithmetic and (
        n_coefficients != 27
        or bounds != (2.0, 23.0)
        or radial_basis != "dirichlet_dc"
        or normalization != "q7"
        or polar.photon_noise is not None
    ):
        raise ValueError(
            "Handoff requires FB27 Dirichlet+DC, q=2-23, Q7 and no photon propagation"
        )
    fields, profile = _solve_frame(
        polar.intensity,
        polar.weights,
        polar.q,
        polar.azimuth_deg,
        normalization,
        bounds,
        int(n_coefficients) // 3,
        radial_basis,
        handoff_arithmetic=handoff_arithmetic,
    )
    frame = PolarFBFrame(*fields, bounds, radial_basis, handoff_profile=profile)
    if polar.photon_noise is not None:
        frame = replace(
            frame,
            photon_covariance=_propagate_photon_covariance(frame, polar.photon_noise),
        )
    return frame


def _fit_frame(*args, **kwargs):
    """Compatibility tuple consumed by the fixed-size FB27/FB33 adapters."""
    return _solve_frame(*args, **kwargs)[0]


def _solve_frame(
    intensity,
    weights,
    q,
    azimuth_deg,
    normalization,
    bounds,
    count,
    radial_basis,
    *,
    nominal_azimuth=True,
    handoff_arithmetic=False,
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
    b, edges = _build_basis(
        tuple(q),
        tuple(phi),
        bounds,
        count,
        radial_basis,
        nominal_azimuth=nominal_azimuth,
        handoff_arithmetic=handoff_arithmetic,
    )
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
    projected = None
    if normalization == "q7":
        band = (q >= Q7_WINDOW[0]) & (q <= Q7_WINDOW[1])
        if not band.any():
            raise ValueError(f"{name} q grid does not sample the Q7 window")
        if handoff_arithmetic:
            with threadpool_limits(limits=1):
                prediction = (b.reshape(-1, 27) @ beta).reshape(w.shape)
            # pyFAI supplies a column-major normalization array. PolarMap keeps
            # a C-order copy; restore the original azimuth reduction order.
            native_weights = np.asfortranarray(w)
            projected = (native_weights * prediction).sum(axis=0) / native_weights.sum(
                axis=0
            )
            profile = projected[band]
        else:
            wq = w[:, band]
            profile = np.einsum("aqk,aq,k->q", b[:, band], wq, beta) / wq.sum(axis=0)
        scale = float(np.median(profile))
    else:
        weights_area = _annular_weights(edges)
        if weights_area.sum() == 0:
            raise ValueError(f"{name} q grid does not overlap the J0 window")
        scale = float(
            (b[0, :, :count] @ beta[:count]) @ (weights_area / weights_area.sum())
        )
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError(f"Nonpositive or invalid {name} {normalization} scale")
    arrays = q.copy(), phi.copy(), beta / scale, w.copy()
    for array in arrays:
        array.flags.writeable = False
    if projected is not None:
        projected /= scale
        projected.flags.writeable = False
    return (*arrays, normalization, scale, float(singular[0] / singular[-1])), projected


@dataclass
class PolarFBTransformer(TransformerMixin, BaseEstimator):
    """Append Fourier--Bessel fits to existing polar maps without rebinning."""

    n_coefficients: int
    normalization: str = "q7"
    radial_basis: str = "dirichlet_dc"
    column: str = "polar_map"
    output_column: str = "polar_fb_frame"
    handoff_arithmetic: bool = False

    def fit(self, X, y=None):
        _validate_fit_options(
            self.n_coefficients, self.radial_basis, self.normalization
        )
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        _validate_fit_options(
            self.n_coefficients, self.radial_basis, self.normalization
        )
        if self.output_column in X or self.column not in X:
            raise ValueError(
                "Polar FB output must be new and the polar map column must exist"
            )
        frames = []
        ids = X["set_path"] if "set_path" in X else X.index
        for scan, polar in zip(ids, X[self.column], strict=True):
            try:
                frames.append(
                    fit_polar_fb(
                        polar,
                        n_coefficients=self.n_coefficients,
                        radial_basis=self.radial_basis,
                        normalization=self.normalization,
                        handoff_arithmetic=self.handoff_arithmetic,
                    )
                )
            except (ValueError, np.linalg.LinAlgError) as exc:
                raise ValueError(f"Polar FB failed for scan {scan}: {exc}") from exc
        return X.assign(**{self.output_column: frames})
