import numpy as np
import pandas as pd
import pytest

from xrd_preprocessing import PolarFBTransformer, PolarMap, fit_polar_fb
from xrd_preprocessing.polar_fb import _build_basis


@pytest.mark.parametrize("count", [3, 24, 27, 30, 33, 54])
def test_coefficient_count_changes_the_fit_not_the_map(count):
    q_bounds = (2.0, 23.0)
    q = 2 + (np.arange(100) + 0.5) * 0.21
    phi = np.arange(-178.0, 180, 4)
    basis, _ = _build_basis(tuple(q), tuple(phi), q_bounds, count // 3, "dirichlet_dc")
    expected = np.r_[4.0, np.linspace(-0.02, 0.04, count - 1)]
    weights = np.zeros((90, 100))
    weights[8:51] = 1
    data = PolarMap(q, phi, np.where(weights > 0, basis @ expected, np.nan), weights)
    frame = fit_polar_fb(data, n_coefficients=count)
    assert frame.n_coefficients == count
    assert frame.coefficient_order[0] == (0, "constant", 0)
    assert frame.coefficient_order[count // 3] == (2, "cos", 0)
    assert frame.coefficient_order[2 * count // 3] == (2, "sin", 0)
    np.testing.assert_allclose(frame.coefficients * frame.scale, expected, atol=1e-10)
    np.testing.assert_array_equal(np.isfinite(frame.reconstruct()), data.coverage)


@pytest.mark.parametrize("count", [True, 0, 12.0, 28, 303])
def test_bad_count_fails_even_on_empty_data(count):
    with pytest.raises(ValueError, match="n_coefficients"):
        PolarFBTransformer(n_coefficients=count).fit(pd.DataFrame())


def test_fb_requires_polar_input_and_preserves_scan_in_error():
    step = PolarFBTransformer(n_coefficients=27)
    with pytest.raises(ValueError, match="polar map column must exist"):
        step.transform(pd.DataFrame({"measurement_data": [np.ones((4, 4))]}))
    with pytest.raises(ValueError, match="scan test-scan.*PolarMap input"):
        step.transform(pd.DataFrame({"polar_map": [None], "set_path": ["test-scan"]}))
