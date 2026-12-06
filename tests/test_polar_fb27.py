import numpy as np
import pandas as pd
import pytest
from scipy.integrate import quad
from scipy.special import jn_zeros, jnp_zeros, jv
from sklearn.base import clone

from xrd_preprocessing import (
    FB27_COEFFICIENT_ORDER,
    FB27_Q_BOUNDS,
    FB27_RADIAL_BASES,
    PolarFB27Transformer,
    PolarFBTransformer,
    PolarTransformer,
    build_pipeline_from_config,
    fit_fb27,
)
from xrd_preprocessing.polar_fb33 import _build_basis


@pytest.mark.parametrize("radial_basis", FB27_RADIAL_BASES)
@pytest.mark.parametrize("normalization", ["q7", "j0"])
def test_weighted_fit_keeps_measured_support_and_recovers_coefficients(
    radial_basis, normalization
):
    grid = np.linspace(*FB27_Q_BOUNDS, 101)
    q, phi = (grid[1:] + grid[:-1]) / 2, np.arange(-178.0, 180, 4)
    b, _ = _build_basis(tuple(q), tuple(phi), FB27_Q_BOUNDS, 9, radial_basis)
    expected = np.r_[4.0, np.linspace(-0.02, 0.04, 26)]
    weights = np.zeros((90, 100))
    weights[8:51] = np.arange(1, 44)[:, None]
    y = b @ expected
    noisy_masked = np.where(weights > 0, y, 10000)
    fit = fit_fb27(
        noisy_masked,
        weights,
        q,
        phi,
        radial_basis=radial_basis,
        normalization=normalization,
    )
    assert fit.radial_basis == radial_basis
    np.testing.assert_array_equal(fit.coverage, weights > 0)
    np.testing.assert_allclose(fit.coefficients * fit.scale, expected, atol=1e-10)
    np.testing.assert_array_equal(np.isfinite(fit.reconstruct()), fit.coverage)
    profile = (y * weights).sum(axis=0) / weights.sum(axis=0)
    np.testing.assert_allclose(fit.project_profile(), profile / fit.scale, atol=1e-10)
    if normalization == "q7":
        assert np.median(
            fit.project_profile()[(q >= 6.7) & (q <= 7.1)]
        ) == pytest.approx(1.0)
    else:
        area = np.diff(grid**2)
        assert (
            b[0, :, :9] @ fit.coefficients[:9]
        ) @ area / area.sum() == pytest.approx(1.0)

    # Check the outer-bin directional term using an independent integral and root table.
    zero = (jnp_zeros if radial_basis == "dini" else jn_zeros)(2, 1)[0]
    lo, hi = grid[-2:]
    radial = quad(lambda x: x * jv(2, zero * x / hi), lo, hi)[0] / ((hi**2 - lo**2) / 2)
    cosine = np.cos(np.deg2rad(2 * phi[10])) * np.sinc(4 / 180)
    assert FB27_COEFFICIENT_ORDER[9] == (2, "cos", 0)
    assert b[10, -1, 9] == pytest.approx(radial * cosine, abs=1e-12)


def test_fb27_rejects_unknown_basis_and_bad_support():
    q = 2 + (np.arange(100) + 0.5) * 0.21
    phi = np.arange(-178.0, 180, 4)
    w = np.ones((90, 100))
    with pytest.raises(ValueError, match="radial_basis"):
        fit_fb27(w, w, q, phi, radial_basis="guess")
    w[:, 5] = 0
    with pytest.raises(ValueError, match="measured sectors"):
        fit_fb27(w, w, q, phi)


def test_nominal_angular_basis_is_unchanged_by_pyfai_endpoint_epsilon():
    q = 2 + (np.arange(100) + 0.5) * 0.21
    phi = np.arange(-178.0, 180, 4)
    expanded = phi + np.linspace(0, 2e-5, len(phi))
    for basis in FB27_RADIAL_BASES:
        standard = _build_basis(tuple(q), tuple(phi), FB27_Q_BOUNDS, 9, basis)[0]
        pyfai = _build_basis(tuple(q), tuple(expanded), FB27_Q_BOUNDS, 9, basis)[0]
        np.testing.assert_array_equal(standard, pyfai)


@pytest.fixture
def detector_rows(tmp_path):
    from pyFAI.integrator.azimuthal import AzimuthalIntegrator

    ai = AzimuthalIntegrator(
        dist=0.03,
        poni1=0.0256,
        poni2=0.0256,
        pixel1=0.0002,
        pixel2=0.0002,
        wavelength=1e-10,
    )
    poni = tmp_path / "test.poni"
    ai.save(str(poni))
    q = ai.array_from_unit((256, 256), unit="q_nm^-1", scale=True)
    raw = 400 + 650 * np.exp(-0.5 * ((q - 14) / 1.8) ** 2)
    mask = np.zeros_like(raw, dtype=bool)
    mask[:, 170:] = True
    return pd.DataFrame(
        [
            dict(
                measurement_data=raw,
                faulty_pixel_mask=mask,
                ponifile=poni.read_text(),
                sample_thickness_mm=21.0,
                calibrant_thickness_mm=20.0,
                radial_profile_data="unchanged",
            )
        ]
    )


def test_pipeline_stage_uses_same_calibrated_detector_mask_for_both_bases(
    detector_rows,
):
    rows = detector_rows
    frames = []
    for radial_basis in FB27_RADIAL_BASES:
        p = build_pipeline_from_config(
            {
                "pipeline": {
                    "steps": [
                        {
                            "name": "fb27",
                            "transformer": "PolarFB27Transformer",
                            "params": {"radial_basis": radial_basis},
                        }
                    ]
                }
            }
        )
        assert isinstance(p.named_steps["fb27"], PolarFB27Transformer)
        assert clone(p.named_steps["fb27"]).radial_basis == radial_basis
        output = p.fit_transform(rows)
        assert (
            "fb27_frame" not in rows
            and output.radial_profile_data.iloc[0] == "unchanged"
        )
        legacy = output.fb27_frame.iloc[0]
        split = build_pipeline_from_config(
            {
                "pipeline": {
                    "steps": [
                        {
                            "name": "polar",
                            "transformer": "PolarTransformer",
                            "params": {"q_bounds": [2.0, 23.0]},
                        },
                        {
                            "name": "fb",
                            "transformer": "PolarFBTransformer",
                            "params": {
                                "n_coefficients": 27,
                                "radial_basis": radial_basis,
                            },
                        },
                        {
                            "name": "other_size",
                            "transformer": "PolarFBTransformer",
                            "params": {
                                "n_coefficients": 30,
                                "output_column": "fb_other",
                            },
                        },
                    ],
                },
            }
        )
        assert isinstance(split.named_steps["polar"], PolarTransformer)
        assert isinstance(split.named_steps["fb"], PolarFBTransformer)
        output = clone(split).fit_transform(rows)
        polar = output.polar_map.iloc[0]
        frame = output.polar_fb_frame.iloc[0]
        np.testing.assert_array_equal(np.isfinite(polar.intensity), polar.coverage)
        np.testing.assert_array_equal(frame.weights, legacy.weights)
        np.testing.assert_array_equal(frame.coefficients, legacy.coefficients)
        np.testing.assert_array_equal(frame.project_profile(), legacy.project_profile())
        np.testing.assert_array_equal(frame.reconstruct(), legacy.reconstruct())
        assert frame.coefficient_order == FB27_COEFFICIENT_ORDER
        assert output.fb_other.iloc[0].n_coefficients == 30
        assert output.radial_profile_data.iloc[0] == "unchanged"
        assert "polar_map" not in rows
        frames.append(frame)
    np.testing.assert_array_equal(frames[0].weights, frames[1].weights)
    assert (~frames[0].coverage).any()
    assert not np.allclose(frames[0].coefficients, frames[1].coefficients)


@pytest.mark.parametrize("normalization", ["q7", "j0"])
def test_photon_covariance_keeps_fit_and_propagates_normalizer(
    detector_rows, normalization
):
    pytest.importorskip("robustness_protocol.adapters.xrd_fb_weighting")
    rows = detector_rows
    brighter = rows.assign(measurement_data=[2 * rows.measurement_data.iat[0]])
    kwargs = {"n_coefficients": 27, "normalization": normalization}
    fixed = PolarFBTransformer(**kwargs).fit_transform(
        PolarTransformer().fit_transform(rows)
    )
    stage = PolarTransformer(propagate_photon_noise=True)
    estimated = [
        PolarFBTransformer(**kwargs)
        .fit_transform(stage.fit_transform(data))
        .polar_fb_frame.iat[0]
        for data in (rows, brighter)
    ]
    dim, bright = estimated
    np.testing.assert_array_equal(
        dim.coefficients, fixed.polar_fb_frame.iat[0].coefficients
    )
    assert fixed.polar_fb_frame.iat[0].photon_covariance is None
    np.testing.assert_allclose(
        dim.coefficients, bright.coefficients, rtol=0, atol=1e-12
    )
    np.testing.assert_allclose(
        dim.photon_covariance, 2 * bright.photon_covariance, rtol=1e-10, atol=1e-15
    )
    assert np.all(dim.profile_photon_variance() >= 0)
    if normalization == "q7":
        band = (dim.q >= 6.7) & (dim.q <= 7.1)
        assert band.sum() == 2
        h = np.einsum("aqk,aq->qk", dim.basis, dim.weights / dim.weights.sum(axis=0))
        anchor = h[band].mean(axis=0)
        assert abs(anchor @ dim.photon_covariance @ anchor) < 1e-15
