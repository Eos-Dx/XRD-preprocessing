"""Label-free bilateral features from the Human-1 FB33 research contract."""

from collections.abc import Sequence

import numpy as np
from numpy.polynomial import Polynomial
from scipy.optimize import curve_fit, least_squares
from scipy.signal import savgol_filter

from .polar_fb33 import FB33Frame

S13A = (
    "z1_weightedrms1",
    "z1_sigma_l1",
    "z1_sigma_r1",
    "z1_mahalanobis1",
    "z1_sigma_l2",
    "z1_sigma_r2",
    "z1_mahalanobis2",
    "left_i20_over_peak14",
    "right_i20_over_peak14",
    "wasserstein_distance_muLR",
    "wasserstein_distance_full_q15",
    "z1_meanrms1",
    "z1_meanrms2",
    "a_bilateral_mean",
    "a_abs_gap",
    "a_within_breast_sd_mean",
    "a_within_breast_sd_gap",
)
FBF17 = (
    "rms_1",
    "spread_l_1",
    "spread_r_1",
    "relative_gap_1",
    "rms_2",
    "spread_l_2",
    "spread_r_2",
    "relative_gap_2",
    "weighted_rms_1",
    "left_i20_ratio",
    "right_i20_ratio",
    "w1_near",
    "w1_full",
    "high_ratio_mean",
    "high_ratio_gap",
    "high_ratio_sd_mean",
    "high_ratio_sd_gap",
)


def fb33_feature_columns(route, selected=None):
    """Resolve an ordered schema; compact routes never guess a fixed panel."""
    if route not in ("S13A", "S13C", "FBF17", "FBF9C"):
        raise ValueError("Expected S13A, S13C, FBF17 or FBF9C")
    full = S13A if route.startswith("S") else FBF17
    if route in ("S13A", "FBF17"):
        if selected is not None and tuple(selected) != full:
            raise ValueError(f"{route} has a fixed full feature order")
        return full
    expected = 13 if route == "S13C" else 9
    if (
        not isinstance(selected, Sequence)
        or isinstance(selected, str)
        or not all(isinstance(x, str) for x in selected)
        or len(selected) != expected
        or len(set(selected)) != expected
        or not set(selected) <= set(full)
    ):
        raise ValueError(
            f"{route} requires an explicit list of {expected} unique known features"
        )
    return tuple(selected)


def _summaries(left, right, prefix):
    values = [x[np.isfinite(x)] for x in (left, right)]
    (lm, rm) = [x.mean() if len(x) else np.nan for x in values]
    (ls, rs) = [x.std(ddof=1) if len(x) >= 2 else np.nan for x in values]
    names = S13A[-4:] if prefix == "a" else FBF17[-4:]
    return dict(
        zip(
            names,
            ((lm + rm) / 2, abs(lm - rm), (ls + rs) / 2, abs(ls - rs)),
            strict=True,
        )
    )


def _gaussian(q, centre, width):
    return np.exp(-0.5 * ((q - centre) / width) ** 2)


def _a_fraction(q, intensity):
    """Reproduce the bounded, unregistered 7--23 fitted-A recipe."""
    dq = np.diff(q)
    edges = np.r_[q[0] - dq[0] / 2, (q[:-1] + q[1:]) / 2, q[-1] + dq[-1] / 2]
    w = np.maximum(0, np.minimum(edges[1:], 17.5) - np.maximum(edges[:-1], 10))
    w /= np.diff(edges)
    keep = w > 0
    x, y, w = q[keep], intensity[keep], w[keep]
    scale = np.average(abs(y), weights=w)
    if scale <= 0:
        raise ValueError("Invalid peak zone")
    target = y / scale

    def error(p):
        bg, slope, amp, centre, width = p
        return np.sqrt(w) * (
            bg + slope * (x - 14) + amp * _gaussian(x, centre, width) - target
        )

    fits = [
        least_squares(
            error,
            [0.7, 0, 0.4, centre, 4.25 / 3],
            bounds=([-5, -1, 0, 12, 0.25], [5, 1, 10, 16, 4]),
            max_nfev=600,
            ftol=1e-9,
            xtol=1e-9,
            gtol=1e-9,
        )
        for centre in (13.0, 14.5)
    ]
    best = min(fits, key=lambda f: float(np.dot(f.fun, f.fun)))
    if not best.success:
        raise ValueError("A peak fit did not converge")
    bg, slope, amp, centre, _ = best.x
    height = (bg + amp + slope * (centre - 14)) * scale
    trough_zone = (q >= 5) & (q <= 10)
    poly = Polynomial.fit(q[trough_zone], intensity[trough_zone], 3)
    roots = poly.deriv().roots()
    roots = roots[np.isreal(roots)].real
    trough = float(np.min(poly(np.r_[5.0, 10.0, roots[(roots > 5) & (roots < 10)]])))
    if not np.isfinite(height) or height <= trough:
        raise ValueError("Fitted peak must exceed the trough")
    keep = (q >= 7) & (q <= 23)

    def model(x, h1, c1, s1, h2, c2, s2):
        return h1 * _gaussian(x, c1, s1) + h2 * _gaussian(x, c2, s2)

    result, _ = curve_fit(
        model,
        q[keep],
        (intensity[keep] - trough) / (height - trough),
        p0=[1, 14, 1.5, 0.5, 21, 3],
        bounds=([0, 12, 0.5, 0, 17, 0.5], [3, 16, 5, 3, 26, 10]),
        maxfev=20000,
    )
    fat, water = result[0] * result[2], result[3] * result[5]
    if fat <= 1e-8 or not np.isfinite(water / fat):
        raise ValueError("Degenerate fitted A fraction")
    return water / (fat + water)


def _w1(q, mass):
    area = mass.sum(axis=0)
    if np.any(area <= 1e-12):
        return np.nan
    cumulative = np.cumsum(mass / area, axis=0)
    return float(np.abs(cumulative[:-1, 0] - cumulative[:-1, 1]) @ np.diff(q))


def _profile_means(q, profiles, left, low):
    keep = q >= low
    q = q[keep]
    smooth = savgol_filter(profiles[:, keep], 11, 3, axis=1)
    near = (q >= 6.45) & (q <= 6.95)  # Historical Kubitsky feature-level reference.
    if near.sum() >= 3:
        anchor = smooth[:, near]
        smooth /= np.maximum(np.abs(np.percentile(anchor, 5, axis=1)), 1e-3)[:, None]
    # The historical common grid is uniform over the intersecting centres.
    q_common = np.linspace(q[0], q[-1], len(q))
    smooth = np.array([np.interp(q_common, q, row) for row in smooth])
    return q_common, np.column_stack(
        (smooth[left].mean(axis=0), smooth[~left].mean(axis=0))
    )


def _profile_features(q, profiles, left):
    out = {}
    smooth = savgol_filter(profiles, 11, 3, axis=1)
    left_profiles, right_profiles = smooth[left], smooth[~left]
    for band, keep in enumerate((q < 15, q >= 15), 1):
        lv, rv = left_profiles[:, keep], right_profiles[:, keep]
        sl, sr = lv.std(axis=0, ddof=1), rv.std(axis=0, ddof=1)
        d2 = (lv.mean(axis=0) - rv.mean(axis=0)) ** 2
        var = sl**2 + sr**2
        if (var > 0).any():
            var = np.maximum(var, np.percentile(var[var > 0], 5))
        precision = 1.0 / (var + 1e-12)
        out.update(
            {
                f"z1_sigma_l{band}": np.sqrt(np.mean(sl**2)),
                f"z1_sigma_r{band}": np.sqrt(np.mean(sr**2)),
                f"z1_mahalanobis{band}": np.sqrt(precision @ d2),
                f"z1_meanrms{band}": np.sqrt(np.mean(d2)),
            }
        )
        if band == 1:
            out["z1_weightedrms1"] = np.sqrt((precision @ d2) / precision.sum())
    qr, means = _profile_means(q, profiles, left, 7.5)
    peak = means[(qr >= 13.5) & (qr <= 14.5)].max(axis=0)
    high = np.median(means[(qr >= 19.5) & (qr <= 20.5)], axis=0)
    if (peak <= 1e-9).any():
        raise ValueError("Positive q14 peak required")
    out["left_i20_over_peak14"], out["right_i20_over_peak14"] = high / peak
    out["wasserstein_distance_muLR"] = _w1(qr, means.clip(0))
    qf, full = _profile_means(q, profiles, left, 1.5)
    out["wasserstein_distance_full_q15"] = _w1(qf, full.clip(0))
    fractions = []
    for row in profiles:
        try:
            fractions.append(_a_fraction(q, row))
        except (ValueError, RuntimeError, FloatingPointError):
            fractions.append(
                np.nan
            )  # Historical fit-failure policy, not a scan exclusion.
    a = np.array(fractions)
    out.update(_summaries(a[left], a[~left], "a"))
    return out


def _gram(columns, weights):
    return (columns.T * (weights / weights.sum())) @ columns


def _rms(delta, gram):
    return np.sqrt(np.maximum(np.einsum("...i,ij,...j->...", delta, gram, delta), 0.0))


def _coefficient_features(q, basis, coverage, left, right):
    support = coverage.sum(axis=0)
    if (support < 3).any():
        raise ValueError("FBF requires >=3 common angular sectors per q bin")
    angular = coverage / support
    kernels = np.einsum("aqk,aq->qk", basis, angular)
    lm, rm = left.mean(axis=0), right.mean(axis=0)
    delta, dl, dr = lm - rm, left - lm, right - rm
    out = {}
    masks = ((q >= 7.5) & (q < 15), (q >= 15) & (q <= 23))
    for i, band in enumerate(masks, 1):
        cols, weights = basis[:, band].reshape(-1, 33), angular[:, band].ravel()
        g = _gram(cols, weights)
        sl = np.sqrt(np.square(_rms(dl, g)).sum() / (len(left) - 1))
        sr = np.sqrt(np.square(_rms(dr, g)).sum() / (len(right) - 1))
        gap = _rms(delta, g)
        out.update(
            {
                f"rms_{i}": gap,
                f"spread_l_{i}": sl,
                f"spread_r_{i}": sr,
                f"relative_gap_{i}": gap / max(np.hypot(sl, sr), 1e-6),
            }
        )
        if i == 1:
            cov = dl.T @ dl / (len(left) - 1) + dr.T @ dr / (len(right) - 1)
            var = np.einsum("bi,ij,bj->b", cols, cov, cols)
            positive = var[(weights > 0) & (var > 0)]
            floor = max(np.quantile(positive, 0.05), 1e-12) if len(positive) else 1e-12
            out["weighted_rms_1"] = _rms(
                delta, _gram(cols, weights / np.maximum(var, floor))
            )
    for name, low in (("near", 7.5), ("full", 2.0)):
        keep = q >= low
        cumulative = np.cumsum(kernels[keep], axis=0) @ np.column_stack((lm, rm))
        delta_mass = np.diff(cumulative, axis=0, prepend=0.0)
        if (delta_mass < -1e-10).any() or (cumulative[-1] <= 0).any():
            out[f"w1_{name}"] = np.nan
        else:
            cdf = cumulative / cumulative[-1]
            out[f"w1_{name}"] = np.abs(cdf[:-1, 0] - cdf[:-1, 1]) @ np.diff(q[keep])

    def band(lo, hi):
        return kernels[(q >= lo) & (q <= hi)].mean(axis=0)

    peak, high, i20 = band(13.5, 14.5), band(18.0, 23.0), band(19.5, 20.5)

    def ratio(x, numerator):
        n, d = x @ numerator, x @ peak
        return np.divide(n, d, out=np.full_like(n, np.nan), where=(d > 0) & (n >= 0))

    out["left_i20_ratio"], out["right_i20_ratio"] = ratio(lm, i20), ratio(rm, i20)
    out.update(_summaries(ratio(left, high), ratio(right, high), "high_ratio"))
    return out


def extract_fb33_features(frames, sides, *, route="S13A", selected=None):
    """One bilateral exam with >=2 selected scans per breast; no label inputs."""
    fields = fb33_feature_columns(route, selected)
    frames = list(frames)
    labels = np.array([str(s).strip().upper() for s in sides])
    if len(frames) != len(labels) or not np.isin(labels, ("LEFT", "RIGHT")).all():
        raise ValueError("Every FB33 scan requires a declared LEFT or RIGHT side")
    left = labels == "LEFT"
    if min(left.sum(), (~left).sum()) < 2:
        raise ValueError("FB33 requires at least two selected scans per side")
    first = frames[0]
    if not isinstance(first, FB33Frame) or any(
        not isinstance(f, FB33Frame)
        or f.normalization != first.normalization
        or not np.allclose(f.q, first.q, atol=1e-10, rtol=0)
        or not np.allclose(f.azimuth_deg, first.azimuth_deg, atol=1e-10, rtol=0)
        for f in frames
    ):
        raise ValueError("All FB33 scans must share one polar grid and normalization")
    if route.startswith("S"):
        stats = _profile_features(
            first.q, np.stack([f.project_profile() for f in frames]), left
        )
    else:
        coefficients = np.stack([f.coefficients for f in frames])
        coverage = np.logical_and.reduce([f.coverage for f in frames])
        stats = _coefficient_features(
            first.q, first.basis, coverage, coefficients[left], coefficients[~left]
        )
    return {key: float(stats[key]) for key in fields}
