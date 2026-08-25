import numpy as np
import pandas as pd
import pytest

from xrd_preprocessing import (
    AzimuthalIntegration,
    PolarCakeResult,
    perform_azimuthal_integration,
    perform_polar_cake_integration,
)
import xrd_preprocessing.azimuthal as azimuthal_module


def fake_poni() -> str:
    return """# Fake PONI for tests
poni_version: 2.1
Detector: Detector
Detector_config: {"pixel1": 0.0001, "pixel2": 0.0001, "max_shape": [16, 16], "orientation": 3}
Distance: 0.1
Poni1: 0.0008
Poni2: 0.0008
Rot1: 0
Rot2: 0
Rot3: 0
Wavelength: 1e-10
"""


def fake_image() -> np.ndarray:
    y, x = np.indices((16, 16))
    return (np.exp(-((x - 8) ** 2 + (y - 8) ** 2) / 20.0) + 0.1).astype(np.float32)


def test_azimuthal_integration_default_npt_is_100():
    integrator = AzimuthalIntegration()

    assert integrator.npt == 100


def test_perform_azimuthal_integration_fake_poni_image():
    row = pd.Series(
        {
            "measurement_data": fake_image(),
            "ponifile": fake_poni(),
            "interpolation_q_range": None,
            "azimuthal_range": None,
            "sample_thickness_mm": 11.0,
        }
    )
    radial, intensity, sigma, distance = perform_azimuthal_integration(
        row,
        npt=32,
        calibration_mode="poni",
        thickness_reference_mm=11.0,
    )

    assert radial.shape == (32,)
    assert intensity.shape == (32,)
    assert sigma is None
    assert distance == 0.1
    assert np.isfinite(intensity).all()


def test_polar_cake_preserves_pyfai_uncertainty_and_axes():
    row = pd.Series(
        {
            "measurement_data": fake_image(),
            "ponifile": fake_poni(),
            "interpolation_q_range": None,
            "azimuthal_range": None,
            "sample_thickness_mm": 11.0,
        }
    )

    result = perform_polar_cake_integration(
        row,
        npt=8,
        npt_azimuthal=6,
        calibration_mode="poni",
        error_model="poisson",
        thickness_reference_mm=11.0,
    )

    assert isinstance(result, PolarCakeResult)
    assert result.q.shape == (8,)
    assert result.azimuth.shape == (6,)
    assert result.intensity.shape == (6, 8)
    assert result.sigma is not None
    assert result.sigma.shape == result.intensity.shape
    assert result.sum_variance is not None
    assert result.sum_variance.shape == result.intensity.shape
    assert result.count is not None
    assert result.count.shape == result.intensity.shape
    assert result.error_model is not None
    assert result.metadata["azimuthal_mode"] == "2D"
    assert result.metadata["azimuthal_error_model"] == "poisson"
    assert result.metadata["pyfai_unit"] == "(q_nm^-1, chi_deg)"


def test_legacy_2d_tuple_and_1d_public_behavior_remain_compatible():
    row = pd.Series(
        {
            "measurement_data": fake_image(),
            "ponifile": fake_poni(),
            "interpolation_q_range": None,
            "azimuthal_range": None,
            "sample_thickness_mm": 11.0,
        }
    )

    q, cake, azimuth, distance = perform_azimuthal_integration(
        row,
        npt=8,
        npt_azimuthal=6,
        mode="2D",
        calibration_mode="poni",
        error_model="poisson",
        thickness_reference_mm=11.0,
    )
    radial_q, radial_intensity, radial_sigma, radial_distance = (
        perform_azimuthal_integration(
            row,
            npt=8,
            mode="1D",
            calibration_mode="poni",
            error_model="poisson",
            thickness_reference_mm=11.0,
        )
    )

    assert q.shape == (8,)
    assert cake.shape == (6, 8)
    assert azimuth.shape == (6,)
    assert distance == 0.1
    assert radial_q.shape == (8,)
    assert radial_intensity.shape == (8,)
    assert radial_sigma.shape == (8,)
    assert radial_distance == 0.1


def test_azimuthal_integration_transform_retains_polar_cake_uncertainty():
    df = pd.DataFrame(
        {
            "measurement_data": [fake_image()],
            "ponifile": [fake_poni()],
            "interpolation_q_range": [None],
            "azimuthal_range": [None],
            "sample_thickness_mm": [11.0],
        }
    )

    out = AzimuthalIntegration(
        npt=8,
        npt_azimuthal=6,
        mode="2D",
        output_column="polar_cake_data",
        q_range_column="polar_cake_q",
        sigma_column="polar_cake_sigma",
        calibration_mode="poni",
        error_model="poisson",
        thickness_reference_mm=11.0,
    ).fit_transform(df)

    assert out["polar_cake_q"].iloc[0].shape == (8,)
    assert out["azimuthal_positions"].iloc[0].shape == (6,)
    assert out["polar_cake_data"].iloc[0].shape == (6, 8)
    assert out["polar_cake_sigma"].iloc[0].shape == (6, 8)
    assert out["polar_cake_sum_variance"].iloc[0].shape == (6, 8)
    assert out["polar_cake_count"].iloc[0].shape == (6, 8)


def test_azimuthal_integration_transform_fake_poni_image():
    df = pd.DataFrame(
        {
            "measurement_data": [fake_image()],
            "ponifile": [fake_poni()],
            "interpolation_q_range": [None],
            "azimuthal_range": [None],
            "sample_thickness_mm": [11.0],
        }
    )
    out = AzimuthalIntegration(
        npt=32,
        calibration_mode="poni",
        thickness_reference_mm=11.0,
    ).fit_transform(df)

    assert out["q_range"].iloc[0].shape == (32,)
    assert out["radial_profile_data"].iloc[0].shape == (32,)
    assert out["radial_profile_sigma"].iloc[0] is None
    assert out["calculated_distance"].iloc[0] == 0.1
    assert bool(out["thickness_adjustment_applied"].iloc[0]) is True
    assert bool(out["thickness_adjustment_reliable"].iloc[0]) is True


def test_azimuthal_integration_uses_row_mask_column():
    image = fake_image()
    df = pd.DataFrame(
        {
            "measurement_data": [image],
            "ponifile": [fake_poni()],
            "interpolation_q_range": [None],
            "azimuthal_range": [None],
            "faulty_pixel_mask": [np.asarray([[8, 8]])],
            "sample_thickness_mm": [11.0],
        }
    )

    out = AzimuthalIntegration(
        npt=32,
        calibration_mode="poni",
        mask_column="faulty_pixel_mask",
        thickness_reference_mm=11.0,
    ).fit_transform(df)

    assert out["q_range"].iloc[0].shape == (32,)
    assert np.isfinite(out["radial_profile_data"].iloc[0]).all()
    assert out["azimuthal_mask_source"].iloc[0] == "faulty_pixel_mask"
    assert out["azimuthal_mask_pixels"].iloc[0] == 1


def test_azimuthal_integration_accepts_faulty_pixel_coordinate_mask():
    image = fake_image()
    df = pd.DataFrame(
        {
            "measurement_data": [image],
            "ponifile": [fake_poni()],
            "interpolation_q_range": [None],
            "azimuthal_range": [None],
            "faulty_pixel_mask": [np.asarray([[8, 8], [8, 9]])],
            "sample_thickness_mm": [11.0],
        }
    )

    out = AzimuthalIntegration(
        npt=32,
        calibration_mode="poni",
        mask_column="faulty_pixel_mask",
        thickness_reference_mm=11.0,
    ).fit_transform(df)

    assert out["q_range"].iloc[0].shape == (32,)
    assert out["azimuthal_mask_source"].iloc[0] == "faulty_pixel_mask"
    assert out["azimuthal_mask_pixels"].iloc[0] == 2


def test_azimuthal_integration_keeps_per_row_mask_counts():
    image = fake_image()
    masks = [np.asarray([[8, 8]]), np.asarray([[8, 8], [8, 9]])]
    df = pd.DataFrame(
        {
            "measurement_data": [image, image],
            "ponifile": [fake_poni(), fake_poni()],
            "interpolation_q_range": [None, None],
            "azimuthal_range": [None, None],
            "faulty_pixel_mask": masks,
            "sample_thickness_mm": [11.0, 11.0],
        }
    )

    out = AzimuthalIntegration(
        npt=32,
        calibration_mode="poni",
        mask_column="faulty_pixel_mask",
        thickness_reference_mm=11.0,
    ).fit_transform(df)

    assert out["azimuthal_mask_pixels"].tolist() == [1, 2]


def test_azimuthal_integration_missing_thickness_raises():
    df = pd.DataFrame(
        {
            "measurement_data": [fake_image()],
            "ponifile": [fake_poni()],
            "interpolation_q_range": [None],
            "azimuthal_range": [None],
        }
    )

    with pytest.raises(ValueError, match="thickness_reference_mm must be set explicitly"):
        AzimuthalIntegration(npt=32, calibration_mode="poni").fit_transform(df)


def test_azimuthal_integration_missing_sample_thickness_raises():
    df = pd.DataFrame(
        {
            "measurement_data": [fake_image()],
            "ponifile": [fake_poni()],
            "interpolation_q_range": [None],
            "azimuthal_range": [None],
        }
    )

    with pytest.raises(ValueError, match="Missing required thickness column: sample_thickness_mm"):
        AzimuthalIntegration(
            npt=32,
            calibration_mode="poni",
            thickness_reference_mm=11.0,
        ).fit_transform(df)


def test_azimuthal_integration_applies_thickness_to_poni_distance():
    df = pd.DataFrame(
        {
            "measurement_data": [fake_image()],
            "ponifile": [fake_poni()],
            "interpolation_q_range": [None],
            "azimuthal_range": [None],
            "sample_thickness_mm": [25.0],
        }
    )

    out = AzimuthalIntegration(
        npt=32,
        calibration_mode="poni",
        thickness_reference_mm=11.0,
    ).fit_transform(df)

    assert bool(out["thickness_adjustment_applied"].iloc[0]) is True
    assert bool(out["thickness_adjustment_reliable"].iloc[0]) is True
    assert out["sample_thickness_mm"].iloc[0] == 25.0
    assert out["thickness_reference_mm"].iloc[0] == 11.0
    assert out["calculated_distance"].iloc[0] == pytest.approx(0.093)


def test_azimuthal_integration_can_use_row_reference_thickness_column():
    df = pd.DataFrame(
        {
            "measurement_data": [fake_image()],
            "ponifile": [fake_poni()],
            "interpolation_q_range": [None],
            "azimuthal_range": [None],
            "sample_thickness_mm": [25.0],
            "calibrant_thickness_mm": [15.0],
        }
    )

    out = AzimuthalIntegration(
        npt=32,
        calibration_mode="poni",
        thickness_reference_column="calibrant_thickness_mm",
    ).fit_transform(df)

    assert out["sample_thickness_mm"].iloc[0] == 25.0
    assert out["thickness_reference_mm"].iloc[0] == 15.0
    assert out["thickness_reference_source"].iloc[0] == "calibrant_thickness_mm"
    assert out["calculated_distance"].iloc[0] == pytest.approx(0.095)


def test_azimuthal_integration_rejects_constructor_thickness_overrides():
    image = fake_image()
    df = pd.DataFrame(
        {
            "measurement_data": [image, image],
            "ponifile": [fake_poni(), fake_poni()],
            "interpolation_q_range": [None, None],
            "azimuthal_range": [None, None],
            "sample_thickness_mm": [25.0, 10.0],
        }
    )

    with pytest.raises(TypeError, match="sample_thickness_mm"):
        AzimuthalIntegration(
            npt=32,
            calibration_mode="poni",
            sample_thickness_mm=[25.0, 10.0],
        )

    with pytest.raises(TypeError, match="thickness_reference_mm must be a scalar"):
        AzimuthalIntegration(
            npt=32,
            calibration_mode="poni",
            thickness_reference_mm=[15.0, 40.0],
        ).fit_transform(df)


def test_azimuthal_integration_reference_thickness_column_missing_raises():
    df = pd.DataFrame(
        {
            "measurement_data": [fake_image()],
            "ponifile": [fake_poni()],
            "interpolation_q_range": [None],
            "azimuthal_range": [None],
            "sample_thickness_mm": [25.0],
        }
    )

    with pytest.raises(ValueError, match="Missing required thickness reference column"):
        AzimuthalIntegration(
            npt=32,
            calibration_mode="poni",
            thickness_reference_column="calibrant_thickness_mm",
        ).fit_transform(df)


def test_adjust_poni_distance_handles_missing_distance():
    text, adjusted = azimuthal_module._adjust_poni_distance(
        "Poni1: 0\n",
        sample_thickness_mm=12,
        reference_thickness_mm=10,
    )

    assert text == "Poni1: 0\n"
    assert adjusted is None


def test_resolve_thickness_error_and_warning_branches():
    row = pd.Series({"sample_thickness_mm": 11.0, "calibrant_thickness_mm": 10.0})

    with pytest.raises(ValueError, match="disabled"):
        azimuthal_module._resolve_thickness(
            row,
            thickness_adjustment=False,
            require_thickness_adjustment=True,
            sample_thickness_column="sample_thickness_mm",
            thickness_reference_mm=10.0,
            thickness_reference_column=None,
        )
    with pytest.raises(ValueError, match="thickness_reference_mm"):
        azimuthal_module._resolve_thickness(
            row,
            thickness_adjustment=True,
            require_thickness_adjustment=True,
            sample_thickness_column="sample_thickness_mm",
            thickness_reference_mm=None,
            thickness_reference_column=None,
        )
    with pytest.raises(ValueError, match="Missing required thickness reference"):
        azimuthal_module._resolve_thickness(
            row,
            thickness_adjustment=True,
            require_thickness_adjustment=True,
            sample_thickness_column="sample_thickness_mm",
            thickness_reference_mm=None,
            thickness_reference_column="missing",
        )
    with pytest.raises(ValueError, match="Invalid thickness reference"):
        azimuthal_module._resolve_thickness(
            pd.Series({"sample_thickness_mm": 11.0, "calibrant_thickness_mm": np.nan}),
            thickness_adjustment=True,
            require_thickness_adjustment=True,
            sample_thickness_column="sample_thickness_mm",
            thickness_reference_mm=None,
            thickness_reference_column="calibrant_thickness_mm",
        )

    with pytest.warns(RuntimeWarning, match="Missing required thickness column"):
        sample, meta = azimuthal_module._resolve_thickness(
            row,
            thickness_adjustment=True,
            require_thickness_adjustment=False,
            sample_thickness_column="missing",
            thickness_reference_mm=10.0,
            thickness_reference_column=None,
        )
    assert sample is None
    assert meta["thickness_adjustment_reliable"] is False
