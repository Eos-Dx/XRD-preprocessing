"""Monte Carlo primitives for XRD measurement-uncertainty experiments."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np

RandomState = int | np.random.Generator | None
NuisanceSampler = Callable[
    [np.random.Generator, tuple[int, ...]], np.ndarray | float
]


@dataclass(frozen=True)
class NuisanceSamplingHooks:
    """Calibrated nuisance samplers separated by acquisition scope.

    Session-shared samplers receive ``(n_draws, n_sessions)`` and represent
    calibration parameters shared by measurements from one ``calib_*`` session.
    Measurement-independent samplers receive ``(n_draws, n_measurements)``.
    Samplers may append trailing parameter dimensions, for example a
    multivariate PONI parameter vector.
    """

    session_shared: Mapping[str, NuisanceSampler] = field(default_factory=dict)
    measurement_independent: Mapping[str, NuisanceSampler] = field(
        default_factory=dict
    )

    def __post_init__(self) -> None:
        session_shared = dict(self.session_shared)
        measurement_independent = dict(self.measurement_independent)
        overlap = session_shared.keys() & measurement_independent.keys()
        if overlap:
            names = ", ".join(sorted(overlap))
            raise ValueError(
                "Nuisance effects cannot be both session-shared and "
                "measurement-independent: " + names
            )
        samplers = (*session_shared.values(), *measurement_independent.values())
        if not all(callable(sampler) for sampler in samplers):
            raise TypeError("Every nuisance sampling hook must be callable.")
        object.__setattr__(self, "session_shared", session_shared)
        object.__setattr__(
            self, "measurement_independent", measurement_independent
        )


@dataclass(frozen=True)
class NuisanceDraws:
    """Nuisance values with explicit calibration-session and measurement scopes."""

    session_shared: Mapping[str, np.ndarray]
    measurement_independent: Mapping[str, np.ndarray]
    calibration_session_ids: tuple[str, ...]
    measurement_session_index: np.ndarray

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "session_shared",
            {
                name: np.asarray(values)
                for name, values in self.session_shared.items()
            },
        )
        object.__setattr__(
            self,
            "measurement_independent",
            {
                name: np.asarray(values)
                for name, values in self.measurement_independent.items()
            },
        )
        object.__setattr__(
            self,
            "measurement_session_index",
            np.asarray(self.measurement_session_index, dtype=int),
        )
        object.__setattr__(
            self,
            "calibration_session_ids",
            tuple(str(value) for value in self.calibration_session_ids),
        )


@dataclass(frozen=True)
class DetectorPoissonDraws:
    """Detector-count draws and separately sampled calibrated nuisance values."""

    counts: np.ndarray
    nuisance: NuisanceDraws


@dataclass(frozen=True)
class DetectorCenteredPoissonDraws:
    """Centered Poisson perturbations of baseline-corrected detector values."""

    values: np.ndarray
    nuisance: NuisanceDraws
    variance_proxy: np.ndarray
    approximation: str = "centered_poisson_on_positive_component"


@dataclass(frozen=True)
class IntegratedGaussianDraws:
    """Approximate Gaussian draws from an integrated profile or polar cake."""

    values: np.ndarray
    nuisance: NuisanceDraws
    approximation: str


def _generator(random_state: RandomState) -> np.random.Generator:
    if isinstance(random_state, np.random.Generator):
        return random_state
    return np.random.default_rng(random_state)


def _positive_draw_count(n_draws: int) -> int:
    if isinstance(n_draws, bool) or int(n_draws) != n_draws or n_draws <= 0:
        raise ValueError("n_draws must be a positive integer.")
    return int(n_draws)


def _measurement_count(values: np.ndarray, measurement_axis: int | None) -> int:
    if measurement_axis is None:
        return 1
    if isinstance(measurement_axis, bool) or not isinstance(
        measurement_axis, (int, np.integer)
    ):
        raise ValueError("measurement_axis must be an integer.")
    axis = int(measurement_axis)
    if axis < 0:
        axis += values.ndim
    if axis < 0 or axis >= values.ndim:
        raise ValueError("measurement_axis is outside the input dimensions.")
    return int(values.shape[axis])


def _sample_hook(
    name: str,
    sampler: NuisanceSampler,
    rng: np.random.Generator,
    leading_shape: tuple[int, ...],
) -> np.ndarray:
    values = np.asarray(sampler(rng, leading_shape))
    if values.shape[: len(leading_shape)] != leading_shape:
        raise ValueError(
            f"Nuisance sampler {name!r} must return leading shape "
            f"{leading_shape}; got {values.shape}."
        )
    return values


def sample_nuisance_effects(
    n_draws: int,
    n_measurements: int,
    *,
    measurement_session_ids: Sequence[str] | None = None,
    hooks: NuisanceSamplingHooks | None = None,
    random_state: RandomState = None,
) -> NuisanceDraws:
    """Sample calibrated random effects without applying a physical transform."""
    n_draws = _positive_draw_count(n_draws)
    if isinstance(n_measurements, bool) or int(n_measurements) != n_measurements:
        raise ValueError("n_measurements must be a positive integer.")
    n_measurements = int(n_measurements)
    if n_measurements <= 0:
        raise ValueError("n_measurements must be a positive integer.")
    hooks = hooks or NuisanceSamplingHooks()
    if measurement_session_ids is None:
        if hooks.session_shared and n_measurements > 1:
            raise ValueError(
                "measurement_session_ids is required when session-shared "
                "nuisance hooks cover multiple measurements."
            )
        session_ids = np.full(n_measurements, "session_0", dtype=object)
    else:
        session_ids = np.asarray(measurement_session_ids, dtype=str)
        if session_ids.shape != (n_measurements,):
            raise ValueError(
                "measurement_session_ids must have one entry per measurement."
            )
        if np.any(np.char.str_len(session_ids) == 0):
            raise ValueError("measurement_session_ids cannot contain empty values.")
    unique_sessions, normalized_session_index = np.unique(
        session_ids, return_inverse=True
    )
    if unique_sessions.size == 0:
        raise ValueError("At least one calibration session is required.")

    rng = _generator(random_state)
    session_shared = {
        name: _sample_hook(
            name, sampler, rng, (n_draws, int(unique_sessions.size))
        )
        for name, sampler in hooks.session_shared.items()
    }
    measurement_independent = {
        name: _sample_hook(name, sampler, rng, (n_draws, n_measurements))
        for name, sampler in hooks.measurement_independent.items()
    }
    return NuisanceDraws(
        session_shared=session_shared,
        measurement_independent=measurement_independent,
        calibration_session_ids=tuple(str(value) for value in unique_sessions),
        measurement_session_index=normalized_session_index,
    )


def sample_detector_poisson(
    expected_counts: np.ndarray,
    n_draws: int,
    *,
    measurement_axis: int | None = None,
    measurement_session_ids: Sequence[str] | None = None,
    nuisance_hooks: NuisanceSamplingHooks | None = None,
    random_state: RandomState = None,
) -> DetectorPoissonDraws:
    """Draw detector photon counts and calibrated nuisance parameters.

    ``expected_counts`` must contain nonnegative detector expectations. Nuisance
    values are returned separately because geometry, thickness, and gain require
    different physical transforms during reintegration.
    """
    expected = np.asarray(expected_counts, dtype=float)
    if expected.ndim < 2:
        raise ValueError("expected_counts must contain at least one 2D detector frame.")
    if not np.isfinite(expected).all():
        raise ValueError("expected_counts must be finite.")
    if np.any(expected < 0):
        raise ValueError("expected_counts must be nonnegative.")
    n_draws = _positive_draw_count(n_draws)
    n_measurements = _measurement_count(expected, measurement_axis)
    rng = _generator(random_state)
    counts = rng.poisson(expected, size=(n_draws, *expected.shape))
    nuisance = sample_nuisance_effects(
        n_draws,
        n_measurements,
        measurement_session_ids=measurement_session_ids,
        hooks=nuisance_hooks,
        random_state=rng,
    )
    return DetectorPoissonDraws(counts=counts, nuisance=nuisance)


def sample_detector_centered_poisson(
    observed_values: np.ndarray,
    n_draws: int,
    *,
    measurement_axis: int | None = None,
    measurement_session_ids: Sequence[str] | None = None,
    nuisance_hooks: NuisanceSamplingHooks | None = None,
    random_state: RandomState = None,
) -> DetectorCenteredPoissonDraws:
    """Perturb finite baseline-corrected detector estimates around themselves.

    The input may contain negative baseline-subtracted values and is therefore
    not treated as direct Poisson counts. For each pixel ``x`` the approximation
    uses ``lambda = max(x, 0)`` and returns
    ``x + Poisson(lambda) - lambda``. The empirical input remains the expected
    value, while only its nonnegative photon component supplies Poisson
    variance. Baseline, gain, and readout uncertainty are not estimated here.
    """
    observed = np.asarray(observed_values, dtype=float)
    if observed.ndim < 2:
        raise ValueError(
            "observed_values must contain at least one 2D detector frame."
        )
    if not np.isfinite(observed).all():
        raise ValueError("observed_values must be finite.")
    n_draws = _positive_draw_count(n_draws)
    n_measurements = _measurement_count(observed, measurement_axis)
    variance_proxy = np.clip(observed, 0.0, None)
    rng = _generator(random_state)
    perturbation = rng.poisson(
        variance_proxy,
        size=(n_draws, *observed.shape),
    ) - variance_proxy
    values = observed[np.newaxis, ...] + perturbation
    nuisance = sample_nuisance_effects(
        n_draws,
        n_measurements,
        measurement_session_ids=measurement_session_ids,
        hooks=nuisance_hooks,
        random_state=rng,
    )
    return DetectorCenteredPoissonDraws(
        values=values,
        nuisance=nuisance,
        variance_proxy=variance_proxy,
    )


def sample_integrated_gaussian(
    mean: np.ndarray,
    n_draws: int,
    *,
    sigma: np.ndarray | None = None,
    covariance: np.ndarray | None = None,
    measurement_axis: int | None = None,
    measurement_session_ids: Sequence[str] | None = None,
    nuisance_hooks: NuisanceSamplingHooks | None = None,
    random_state: RandomState = None,
) -> IntegratedGaussianDraws:
    """Approximately sample an integrated profile or cake.

    ``sigma`` assumes independent integrated bins. ``covariance`` retains a full
    flattened-bin covariance. Both paths are approximations because detector
    integration and downstream normalization can be nonlinear.
    """
    mean_array = np.asarray(mean, dtype=float)
    if mean_array.ndim == 0 or not np.isfinite(mean_array).all():
        raise ValueError("mean must be a finite profile or polar-cake array.")
    if (sigma is None) == (covariance is None):
        raise ValueError("Provide exactly one of sigma or covariance.")
    n_draws = _positive_draw_count(n_draws)
    n_measurements = _measurement_count(mean_array, measurement_axis)
    rng = _generator(random_state)

    if sigma is not None:
        sigma_array = np.asarray(sigma, dtype=float)
        if sigma_array.shape != mean_array.shape:
            raise ValueError("sigma shape must match mean shape.")
        if not np.isfinite(sigma_array).all() or np.any(sigma_array < 0):
            raise ValueError("sigma must be finite and nonnegative.")
        values = rng.normal(
            loc=mean_array,
            scale=sigma_array,
            size=(n_draws, *mean_array.shape),
        )
        approximation = "integrated_independent_gaussian"
    else:
        covariance_array = np.asarray(covariance, dtype=float)
        expected_shape = (mean_array.size, mean_array.size)
        if covariance_array.shape != expected_shape:
            raise ValueError(
                f"covariance shape must be {expected_shape}; "
                f"got {covariance_array.shape}."
            )
        if not np.isfinite(covariance_array).all():
            raise ValueError("covariance must be finite.")
        if not np.allclose(covariance_array, covariance_array.T):
            raise ValueError("covariance must be symmetric.")
        eigenvalues = np.linalg.eigvalsh(covariance_array)
        tolerance = 1e-10 * max(1.0, float(np.max(np.abs(eigenvalues))))
        if float(np.min(eigenvalues)) < -tolerance:
            raise ValueError("covariance must be positive semidefinite.")
        eigenvalues, eigenvectors = np.linalg.eigh(covariance_array)
        covariance_root = eigenvectors * np.sqrt(np.clip(eigenvalues, 0.0, None))
        standard_normal = rng.normal(size=(n_draws, mean_array.size))
        correlated_noise = np.einsum(
            "di,ji->dj", standard_normal, covariance_root, optimize=False
        )
        flat_values = mean_array.reshape(-1) + correlated_noise
        values = flat_values.reshape(n_draws, *mean_array.shape)
        approximation = "integrated_covariance_gaussian"

    nuisance = sample_nuisance_effects(
        n_draws,
        n_measurements,
        measurement_session_ids=measurement_session_ids,
        hooks=nuisance_hooks,
        random_state=rng,
    )
    return IntegratedGaussianDraws(
        values=values,
        nuisance=nuisance,
        approximation=approximation,
    )
