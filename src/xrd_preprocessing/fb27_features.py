"""Bilateral SD7DB and W5N features for the reviewed, equal-weight FB27 contract."""

import numpy as np
from scipy import sparse
from scipy.signal import savgol_filter

from .fb33_features import _profile_means
from .polar import AZIMUTH_BOUNDS
from .polar_fb import PolarFBFrame, _uniform_edges
from .polar_fb33 import FB27_COEFFICIENT_ORDER, FB27_Q_BOUNDS

SD7DB = (
    "z1_mahalanobis1",
    "contralateral_i20_over_peak14",
    "wasserstein_distance_full_q2",
    "z1_meanrms1",
    "wasserstein_distance_muLR",
    "biopsied_normal_center",
    "biopsied_normal_boundary",
)
W5N = (
    "fb27_spread_scaled_gap",
    "fb27_contra_higher_radial_share",
    "fb27_w1_by_block",
    "fb27_biopsy_w1_to_normal",
    "fb27_contra_w1_to_normal",
)
EPS = 1e-12


def fb27_feature_columns(route: str) -> tuple[str, ...]:
    """The order is part of each fitted estimator's input contract."""
    if route == "SD7DB":
        return SD7DB
    if route == "W5N":
        return W5N
    raise ValueError("Expected SD7DB or W5N")


def _exam(frames, biopsied):
    frames = tuple(frames)
    roles = np.asarray(biopsied)
    if (
        roles.dtype != np.bool_
        or roles.shape != (len(frames),)
        or min(roles.sum(), (~roles).sum()) < 2
    ):
        raise ValueError("Expected boolean biopsy roles and >=2 scans per breast")
    for frame in frames:
        if (
            not isinstance(frame, PolarFBFrame)
            or frame.q_bounds != FB27_Q_BOUNDS
            or frame.radial_basis != "dirichlet_dc"
            or frame.normalization != "q7"
            or frame.coefficients.shape != (27,)
            or frame.coefficient_order != FB27_COEFFICIENT_ORDER
            or not np.isfinite(frame.coefficients).all()
        ):
            raise ValueError("Expected Dirichlet+DC FB27, q=2-23 and Q7 normalization")
        _uniform_edges(frame.q, 100, FB27_Q_BOUNDS, atol=4e-6)
        _uniform_edges(frame.azimuth_deg, 90, AZIMUTH_BOUNDS, atol=4e-5)
        if not np.allclose(frame.q, frames[0].q, rtol=0, atol=1e-10):
            raise ValueError("Mismatched FB27 grids")
    return frames, roles, np.stack([f.coefficients for f in frames])


def _profile_w1(q, profiles):
    # Keep the original one-dimensional reductions, not a matrix dot product.
    a, b = profiles.T.clip(0)
    if min(a.sum(), b.sum()) <= EPS:
        raise ValueError("Empty profile mass")
    gap = np.abs(np.cumsum(a / a.sum()) - np.cumsum(b / b.sum()))
    return np.sum(gap[:-1] * np.diff(q))


def _profile_terms(q, profiles, roles):
    smooth = np.stack([savgol_filter(row, 11, 3) for row in profiles])
    a, b = smooth[roles], smooth[~roles]
    zone = q < 15
    gap = (a.mean(axis=0) - b.mean(axis=0))[zone]
    variance = (a.std(axis=0, ddof=1) ** 2 + b.std(axis=0, ddof=1) ** 2)[zone]
    positive = variance[variance > 0]
    if positive.size:
        variance = np.maximum(variance, np.percentile(positive, 5))

    # Preserve the secondary profile reference and smooth each window independently.
    wide_q, wide = _profile_means(q, profiles, roles, 2.0)
    near_q, near = _profile_means(q, profiles, roles, 7.5)
    peaks = near[(near_q >= 13.5) & (near_q <= 14.5)].max(axis=0)
    if np.any(peaks <= 1e-9):
        raise ValueError("Expected positive q14 peaks")
    opposite = near[(near_q >= 19.5) & (near_q <= 20.5), 1]
    return (
        np.sqrt(np.sum(gap**2 / (variance + EPS))),
        np.median(opposite) / peaks[1],
        _profile_w1(wide_q, wide),
        np.sqrt(np.mean(gap**2)),
        _profile_w1(near_q, near),
    )


def _normal_distances(cloud, scans):
    """Average scan distances, not the distance of an averaged breast vector."""
    try:
        import osqp
    except ImportError as exc:
        raise ImportError("SD7DB requires xrd-preprocessing[fb27]") from exc

    center = cloud.mean(axis=0)
    v, query = cloud - center, scans - center
    n = len(v)
    # Project onto the closed convex hull: nonnegative weights summing to one.
    solver = osqp.OSQP()
    solver.setup(
        P=sparse.csc_matrix(np.triu(v @ v.T)),
        q=np.zeros(n),
        A=sparse.vstack([sparse.eye(n), np.ones((1, n))], format="csc"),
        l=np.r_[np.zeros(n), 1.0],
        u=np.r_[np.full(n, np.inf), 1.0],
        eps_abs=1e-9,
        eps_rel=1e-9,
        max_iter=20000,
        polishing=True,
        verbose=False,
    )
    distances = []
    for x in query:
        solver.update(q=-(v @ x))
        result = solver.solve(raise_error=False)
        if result.info.status not in {"solved", "solved inaccurate"}:
            raise ValueError("Convex projection did not converge")
        w = result.x
        point = w @ v
        residue = x - point
        if max(abs(w.sum() - 1), -w.min(), ((v - point) @ residue).max()) > 1e-7:
            raise ValueError("Convex projection failed its optimality check")
        distances.append(np.linalg.norm(residue))
    return np.linalg.norm(query, axis=1).mean(), np.mean(distances)


def _block_w1(a, b):
    """Transport squared mass along radial order, never across angular blocks."""
    vectors = np.stack([a, b])
    norms = np.linalg.norm(vectors, axis=1)
    if (norms <= EPS).any():
        raise ValueError("Zero squared mass in mean breast vector")
    mass = (vectors / norms[:, None]).reshape(2, 3, 9) ** 2
    shares = mass.sum(axis=2)
    cdf = np.cumsum(
        np.divide(
            mass,
            shares[:, :, None],
            out=np.zeros_like(mass),
            where=shares[:, :, None] > 0,
        ),
        axis=2,
    )
    common = np.minimum(*shares)
    distances = np.abs(cdf[0, :, :-1] - cdf[1, :, :-1]).sum(axis=1)
    return float(common @ distances / common.sum()) if common.sum() > EPS else 0.0


def _coefficient_terms(c, roles, center):
    a, b = c[roles], c[~roles]
    ma, mb = a.mean(axis=0), b.mean(axis=0)
    pooled = a.var(axis=0, ddof=1) + b.var(axis=0, ddof=1)
    positive = pooled[pooled > 0]
    floor = max(EPS, float(np.percentile(positive, 5))) if len(positive) else EPS
    energy = mb.reshape(3, 9) ** 2
    if energy.sum() <= EPS:
        raise ValueError("Zero squared mass in contralateral mean vector")
    return (
        np.sqrt(np.sum((ma - mb) ** 2 / np.maximum(pooled, floor))),
        energy[:, 1:].sum() / energy.sum(),
        _block_w1(ma, mb),
        _block_w1(ma, center),
        _block_w1(mb, center),
    )


def extract_fb27_features(frames, biopsied, normal, *, route, normal_center=None):
    """One reviewed bilateral exam and an independent FB27/Q7 NORMAL scan bank."""
    fields = fb27_feature_columns(route)
    frames, roles, coefficients = _exam(frames, biopsied)
    cloud = np.asarray(normal, dtype=float)
    if (
        cloud.ndim != 2
        or not len(cloud)
        or cloud.shape[1] != 27
        or not np.isfinite(cloud).all()
    ):
        raise ValueError("Invalid FB27 NORMAL reference")
    if route == "SD7DB":
        if normal_center is not None:
            raise ValueError("SD7DB uses the NORMAL bank, not a separate center")
        profiles = np.stack([f.project_profile() for f in frames])
        values = (
            *_profile_terms(frames[0].q, profiles, roles),
            *_normal_distances(cloud, coefficients[roles]),
        )
    else:
        center = cloud.mean(axis=0)
        if normal_center is not None:
            supplied = np.asarray(normal_center, dtype=float)
            if supplied.shape != (27,) or not np.allclose(
                supplied, center, rtol=0, atol=1e-12
            ):
                raise ValueError("W5N center does not match the NORMAL bank")
            center = supplied
        values = _coefficient_terms(coefficients, roles, center)
    if not np.isfinite(values).all():
        raise ValueError(f"Nonfinite {route} features")
    return dict(zip(fields, map(float, values), strict=True))
