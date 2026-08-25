import numpy as np
import pytest

from xrd_preprocessing import (
    NuisanceSamplingHooks,
    sample_detector_centered_poisson,
    sample_detector_poisson,
    sample_integrated_gaussian,
)


def _normal_sampler(mean: float, sigma: float):
    def sample(rng: np.random.Generator, shape: tuple[int, ...]) -> np.ndarray:
        return rng.normal(mean, sigma, size=shape)

    return sample


def _vector_normal_sampler(size: int):
    def sample(rng: np.random.Generator, shape: tuple[int, ...]) -> np.ndarray:
        return rng.normal(size=(*shape, size))

    return sample


def test_detector_poisson_is_seeded_nonnegative_and_shape_preserving():
    expected = np.asarray([[0.0, 2.5], [10.0, 100.0]])

    first = sample_detector_poisson(expected, 5, random_state=42)
    second = sample_detector_poisson(expected, 5, random_state=42)

    assert first.counts.shape == (5, 2, 2)
    assert np.array_equal(first.counts, second.counts)
    assert np.all(first.counts >= 0)
    assert np.issubdtype(first.counts.dtype, np.integer)


def test_detector_poisson_rejects_negative_expected_counts():
    with pytest.raises(ValueError, match="nonnegative"):
        sample_detector_poisson(np.asarray([[1.0, -0.1]]), 2, random_state=1)


def test_centered_poisson_accepts_negative_baseline_corrected_values():
    observed = np.asarray([[-2.0, 0.0, 4.5]])

    first = sample_detector_centered_poisson(observed, 10, random_state=9)
    second = sample_detector_centered_poisson(observed, 10, random_state=9)

    assert first.values.shape == (10, 1, 3)
    assert np.array_equal(first.values, second.values)
    assert np.all(first.values[:, 0, 0] == -2.0)
    assert np.all(first.values[:, 0, 1] == 0.0)
    assert np.array_equal(first.variance_proxy, np.asarray([[0.0, 0.0, 4.5]]))
    assert first.approximation == "centered_poisson_on_positive_component"


def test_centered_poisson_preserves_observed_expectation():
    observed = np.asarray([[1.0, 10.0, 100.0]])

    result = sample_detector_centered_poisson(observed, 50_000, random_state=3)

    assert np.mean(result.values, axis=0) == pytest.approx(observed, abs=0.06)


def test_nuisance_hooks_keep_session_and_measurement_scopes_distinct():
    expected = np.ones((3, 2, 2))
    hooks = NuisanceSamplingHooks(
        session_shared={"poni": _vector_normal_sampler(4)},
        measurement_independent={"thickness": _normal_sampler(10.0, 0.2)},
    )

    result = sample_detector_poisson(
        expected,
        7,
        measurement_axis=0,
        measurement_session_ids=["calib_a", "calib_a", "calib_b"],
        nuisance_hooks=hooks,
        random_state=12,
    )

    assert result.counts.shape == (7, 3, 2, 2)
    assert result.nuisance.session_shared["poni"].shape == (7, 2, 4)
    assert result.nuisance.measurement_independent["thickness"].shape == (7, 3)
    assert result.nuisance.calibration_session_ids == ("calib_a", "calib_b")
    assert np.array_equal(
        result.nuisance.measurement_session_index,
        np.asarray([0, 0, 1]),
    )


def test_session_shared_hooks_require_session_ids_for_multiple_measurements():
    hooks = NuisanceSamplingHooks(
        session_shared={"distance": _normal_sampler(0.1, 0.001)}
    )

    with pytest.raises(ValueError, match="measurement_session_ids is required"):
        sample_detector_poisson(
            np.ones((2, 3, 3)),
            2,
            measurement_axis=0,
            nuisance_hooks=hooks,
            random_state=4,
        )


def test_integrated_sigma_gaussian_is_seeded_and_preserves_cake_shape():
    mean = np.arange(12, dtype=float).reshape(3, 4)
    sigma = np.full_like(mean, 0.2)

    first = sample_integrated_gaussian(
        mean,
        6,
        sigma=sigma,
        random_state=17,
    )
    second = sample_integrated_gaussian(
        mean,
        6,
        sigma=sigma,
        random_state=17,
    )

    assert first.values.shape == (6, 3, 4)
    assert np.array_equal(first.values, second.values)
    assert first.approximation == "integrated_independent_gaussian"


def test_integrated_covariance_gaussian_preserves_covariance():
    mean = np.asarray([1.0, 2.0])
    covariance = np.asarray([[1.0, 0.75], [0.75, 2.0]])

    result = sample_integrated_gaussian(
        mean,
        20_000,
        covariance=covariance,
        random_state=8,
    )
    observed_covariance = np.cov(result.values, rowvar=False)

    assert result.values.shape == (20_000, 2)
    assert result.approximation == "integrated_covariance_gaussian"
    assert observed_covariance == pytest.approx(covariance, abs=0.04)


def test_integrated_gaussian_validates_uncertainty_inputs():
    mean = np.ones(3)

    with pytest.raises(ValueError, match="exactly one"):
        sample_integrated_gaussian(mean, 2, random_state=1)
    with pytest.raises(ValueError, match="sigma shape"):
        sample_integrated_gaussian(mean, 2, sigma=np.ones(2), random_state=1)
    with pytest.raises(ValueError, match="positive semidefinite"):
        sample_integrated_gaussian(
            mean[:2],
            2,
            covariance=np.asarray([[1.0, 2.0], [2.0, 1.0]]),
            random_state=1,
        )
