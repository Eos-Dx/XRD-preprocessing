import numpy as np
import pandas as pd
import pytest

from xrd_preprocessing import (
    PolarFB33Transformer,
    build_pipeline_from_config,
    extract_fb33_features,
    fb33_feature_columns,
    fit_fb33,
)
from xrd_preprocessing.polar_fb33 import FB33Frame, _basis


@pytest.fixture
def polar_data():
    q = 1.5 + (np.arange(100) + 0.5) * 0.215
    phi = -180 + (np.arange(90) + 0.5) * 4
    basis, edges = _basis(tuple(q), tuple(phi))
    profile = (
        1
        + 2 * np.exp(-0.5 * ((q - 14) / 1.6) ** 2)
        + 0.7 * np.exp(-0.5 * ((q - 20) / 2) ** 2)
    )
    beta = np.r_[
        np.linalg.lstsq(basis[0, :, :11], profile, rcond=None)[0],
        np.linspace(-0.02, 0.03, 22),
    ]
    weights = np.zeros((90, 100))
    weights[12:45] = np.arange(1, 34)[:, None]
    return q, phi, basis, edges, beta, weights


@pytest.mark.parametrize("normalization", ["q7", "j0"])
def test_masked_fit_recovers_scaled_coefficients(polar_data, normalization):
    q, phi, basis, edges, beta, weights = polar_data
    y = basis @ beta
    y[weights == 0] = np.nan
    frame = fit_fb33(y, weights, q, phi, normalization=normalization)
    np.testing.assert_allclose(frame.coefficients * frame.scale, beta, atol=1e-9)
    measured = np.nansum(y * weights, axis=0) / weights.sum(axis=0)
    np.testing.assert_allclose(
        frame.project_profile(), measured / frame.scale, atol=1e-9
    )
    if normalization == "q7":
        assert np.median(
            frame.project_profile()[(q >= 6.7) & (q <= 7.1)]
        ) == pytest.approx(1)
    else:
        area = np.maximum(np.diff(np.maximum(edges, 2.0) ** 2), 0.0)
        assert (
            basis[0, :, :11] @ frame.coefficients[:11]
        ) @ area / area.sum() == pytest.approx(1)


def test_routes_have_explicit_feature_order(polar_data, monkeypatch):
    q, phi, basis, _, beta, weights = polar_data
    frames = [
        fit_fb33(basis @ (beta + i * np.linspace(0, 0.006, 33)), weights, q, phi)
        for i in range(4)
    ]
    sides = ["Left", "Left", "Right", "Right"]
    s13 = extract_fb33_features(frames, sides)
    assert tuple(s13) == fb33_feature_columns("S13A")
    assert np.isfinite(list(s13.values())).all()
    panel_s13 = tuple(s13)[-13:]
    reduced = extract_fb33_features(frames, sides, route="S13C", selected=panel_s13)
    assert reduced == {name: s13[name] for name in panel_s13}

    def forbidden(self):
        raise AssertionError("FBF must not build a per-scan integrated profile")

    monkeypatch.setattr(FB33Frame, "project_profile", forbidden)
    fbf = extract_fb33_features(frames, sides, route="FBF17")
    assert tuple(fbf) == fb33_feature_columns("FBF17")
    assert np.isfinite(list(fbf.values())).all()
    panel_fbf = tuple(fbf)[:9]
    reduced = extract_fb33_features(frames, sides, route="FBF9C", selected=panel_fbf)
    assert reduced == {name: fbf[name] for name in panel_fbf}
    with pytest.raises(ValueError, match="explicit list"):
        fb33_feature_columns("FBF9C")
    with pytest.raises(ValueError, match="two selected scans"):
        extract_fb33_features(frames[:3], sides[:3])


def test_missing_coverage_is_rejected(polar_data):
    q, phi, basis, _, beta, weights = polar_data
    weights[:, 12] = 0
    with pytest.raises(ValueError, match="measured sectors"):
        fit_fb33(basis @ beta, weights, q, phi)


def test_detector_integration_and_yaml_registration(tmp_path):
    pipeline = build_pipeline_from_config(
        {
            "pipeline": {
                "steps": [
                    {
                        "name": "fb33",
                        "transformer": "PolarFB33Transformer",
                        "params": {},
                    }
                ]
            }
        }
    )
    assert isinstance(pipeline.named_steps["fb33"], PolarFB33Transformer)
    from pyFAI.integrator.azimuthal import AzimuthalIntegrator

    ai = AzimuthalIntegrator(
        dist=0.03,
        poni1=0.0256,
        poni2=0.0256,
        pixel1=0.0002,
        pixel2=0.0002,
        wavelength=1e-10,
    )
    poni = tmp_path / "synthetic.poni"
    ai.save(str(poni))
    q = ai.array_from_unit((256, 256), unit="q_nm^-1", scale=True)
    raw = 400 + 650 * np.exp(-0.5 * ((q - 14) / 1.8) ** 2)
    mask = np.zeros_like(raw, dtype=bool)
    mask[:, 180:] = True
    data = pd.DataFrame(
        [
            {
                "measurement_data": raw,
                "faulty_pixel_mask": mask,
                "ponifile": poni.read_text(),
                "radial_profile_data": "unchanged",
                "sample_thickness_mm": 21.0,
                "calibrant_thickness_mm": 20.0,
            }
        ]
    )
    output = pipeline.fit_transform(data)
    assert output.radial_profile_data.tolist() == ["unchanged"]
    assert "fb33_frame" not in data.columns
    assert output.fb33_frame.iloc[0].coefficients.shape == (33,)
