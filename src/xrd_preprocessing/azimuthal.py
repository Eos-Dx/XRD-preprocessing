"""Azimuthal integration transformers and thickness-corrected pyFAI helpers."""

from __future__ import annotations

import copy
from collections.abc import Mapping
from dataclasses import dataclass
from functools import lru_cache
from typing import Any
import warnings

import numpy as np
import pandas as pd

from ._compat import BaseEstimator, TransformerMixin
from .faulty_pixels import create_mask


@dataclass(frozen=True)
class PolarCakeResult:
    """Structured pyFAI 2D integration result on fixed q and azimuth axes."""

    intensity: np.ndarray
    q: np.ndarray
    azimuth: np.ndarray
    sigma: np.ndarray | None
    sum_variance: np.ndarray | None
    count: np.ndarray | None
    error_model: str | None
    distance_m: float
    metadata: Mapping[str, object]

    def __post_init__(self) -> None:
        intensity = np.asarray(self.intensity)
        q = np.asarray(self.q)
        azimuth = np.asarray(self.azimuth)
        expected_shape = (azimuth.size, q.size)
        if q.ndim != 1 or azimuth.ndim != 1:
            raise ValueError("Polar-cake q and azimuth axes must be one-dimensional.")
        if intensity.shape != expected_shape:
            raise ValueError(
                "Polar-cake intensity shape must be (azimuth bins, q bins); "
                f"expected {expected_shape}, got {intensity.shape}."
            )
        for name, value in (
            ("sigma", self.sigma),
            ("sum_variance", self.sum_variance),
            ("count", self.count),
        ):
            if value is not None and np.asarray(value).shape != expected_shape:
                raise ValueError(
                    f"Polar-cake {name} shape must match intensity shape "
                    f"{expected_shape}."
                )
        object.__setattr__(self, "intensity", intensity)
        object.__setattr__(self, "q", q)
        object.__setattr__(self, "azimuth", azimuth)
        if self.sigma is not None:
            object.__setattr__(self, "sigma", np.asarray(self.sigma))
        if self.sum_variance is not None:
            object.__setattr__(self, "sum_variance", np.asarray(self.sum_variance))
        if self.count is not None:
            object.__setattr__(self, "count", np.asarray(self.count))
        if self.error_model is not None:
            object.__setattr__(self, "error_model", str(self.error_model))
        object.__setattr__(self, "distance_m", float(self.distance_m))
        object.__setattr__(self, "metadata", dict(self.metadata))


@dataclass(frozen=True)
class _RadialIntegrationResult:
    q: np.ndarray
    intensity: np.ndarray
    sigma: np.ndarray | None
    distance_m: float
    metadata: Mapping[str, object]


def _pyfai():
    try:
        import pyFAI
        from pyFAI.detectors import Detector

    except Exception as exc:
        raise ImportError("pyFAI is required for azimuthal integration") from exc
    AzimuthalIntegrator = _azimuthal_integrator_class()
    return pyFAI, Detector, AzimuthalIntegrator


def _azimuthal_integrator_class():
    try:
        from pyFAI.integrator.azimuthal import AzimuthalIntegrator
    except ImportError:
        from pyFAI.azimuthalIntegrator import AzimuthalIntegrator
    return AzimuthalIntegrator


def _integrator_from_dataframe(
    pixel_size_m: float,
    center_col: float,
    center_row: float,
    wavelength_angstrom: float,
    distance_mm: float,
):
    _, Detector, AzimuthalIntegrator = _pyfai()
    detector = Detector(pixel_size_m, pixel_size_m)
    ai = AzimuthalIntegrator(detector=detector)
    ai.setFit2D(distance_mm, center_col, center_row, wavelength=wavelength_angstrom)
    return ai


@lru_cache(maxsize=128)
def _integrator_from_poni_text(poni_text: str):
    import os
    import tempfile

    pyFAI, _, _ = _pyfai()
    fd, path = tempfile.mkstemp(suffix=".poni")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(poni_text)
        return pyFAI.load(path)
    finally:
        os.unlink(path)


def _copy_integrator_from_poni_text(poni_text: str):
    return copy.deepcopy(_integrator_from_poni_text(poni_text))


def _adjust_integrator_distance(
    ai,
    sample_thickness_mm: float,
    reference_thickness_mm: float = 0.0,
) -> float:
    adjusted = float(ai.dist) - 0.5 * (
        float(sample_thickness_mm) - float(reference_thickness_mm)
    ) * 1e-3
    ai.set_dist(float(adjusted))
    return float(adjusted)


def _adjust_poni_distance(
    poni_text: str,
    sample_thickness_mm: float,
    reference_thickness_mm: float = 0.0,
) -> tuple[str, float | None]:
    anchor = "Distance:"
    pos = poni_text.find(anchor)
    if pos < 0:
        return poni_text, None
    start = pos + len(anchor)
    while start < len(poni_text) and poni_text[start] in " \t":
        start += 1
    end = poni_text.find("\n", start)
    if end < 0:
        end = len(poni_text)
    distance_m = float(poni_text[start:end])
    adjusted = distance_m - 0.5 * (
        float(sample_thickness_mm) - float(reference_thickness_mm)
    ) * 1e-3
    return poni_text[:start] + f"{adjusted:.6f}" + poni_text[end:], float(adjusted)


def estimate_poni_q_range_nm_inv(
    poni_text: str,
    *,
    shape: tuple[int, int] | None = None,
    sample_thickness_mm: float | None = None,
    thickness_reference_mm: float = 0.0,
) -> tuple[float, float, float]:
    """Estimate available q range from PONI geometry without integrating image data."""
    if sample_thickness_mm is not None:
        ai = _copy_integrator_from_poni_text(str(poni_text))
        adjusted_distance = _adjust_integrator_distance(
            ai,
            sample_thickness_mm=float(sample_thickness_mm),
            reference_thickness_mm=float(thickness_reference_mm),
        )
    else:
        ai = _integrator_from_poni_text(str(poni_text))
        adjusted_distance = float(ai.dist)
    q_array = ai.qArray(shape) if shape is not None else ai.qArray()
    finite_q = np.asarray(q_array, dtype=float)
    finite_q = finite_q[np.isfinite(finite_q)]
    if finite_q.size == 0:
        raise ValueError("PONI geometry produced no finite q values.")
    return float(np.nanmin(finite_q)), float(np.nanmax(finite_q)), adjusted_distance


def _thickness_metadata(
    *,
    applied: bool,
    reliable: bool,
    warning_message: str,
    sample_thickness_mm: float | None,
    reference_thickness_mm: float | None,
    reference_source: str,
) -> dict[str, object]:
    return {
        "thickness_adjustment_applied": bool(applied),
        "thickness_adjustment_reliable": bool(reliable),
        "thickness_adjustment_warning": warning_message,
        "sample_thickness_mm": sample_thickness_mm,
        "thickness_reference_mm": (
            float(reference_thickness_mm) if reference_thickness_mm is not None else None
        ),
        "thickness_reference_source": reference_source,
    }


def _resolve_reference_thickness(
    row: pd.Series,
    *,
    thickness_reference_mm: float | None,
    thickness_reference_column: str | None,
) -> tuple[float | None, str]:
    if thickness_reference_column is None:
        return thickness_reference_mm, "constant"
    if thickness_reference_column not in row.index:
        raise ValueError(
            f"Missing required thickness reference column: {thickness_reference_column}"
        )
    row_reference_mm = _finite_float(row[thickness_reference_column])
    if row_reference_mm is None:
        raise ValueError(
            f"Invalid thickness reference value in column: {thickness_reference_column}"
        )
    return row_reference_mm, thickness_reference_column


def _resolve_thickness(
    row: pd.Series,
    *,
    thickness_adjustment: bool,
    require_thickness_adjustment: bool,
    sample_thickness_column: str,
    thickness_reference_mm: float | None,
    thickness_reference_column: str | None,
) -> tuple[float | None, dict[str, object]]:
    resolved_reference_mm, reference_source = _resolve_reference_thickness(
        row,
        thickness_reference_mm=thickness_reference_mm,
        thickness_reference_column=thickness_reference_column,
    )
    if not thickness_adjustment:
        message = (
            "Thickness adjustment disabled; azimuthal integration is unreliable for thick samples."
            if require_thickness_adjustment
            else ""
        )
        if require_thickness_adjustment:
            raise ValueError(message)
        if message:
            warnings.warn(message, RuntimeWarning, stacklevel=3)
        return None, _thickness_metadata(
            applied=False,
            reliable=not require_thickness_adjustment,
            warning_message=message,
            sample_thickness_mm=None,
            reference_thickness_mm=resolved_reference_mm,
            reference_source=reference_source,
        )

    if resolved_reference_mm is None:
        raise ValueError("thickness_reference_mm must be set explicitly.")

    if sample_thickness_column not in row.index:
        message = f"Missing required thickness column: {sample_thickness_column}"
        if require_thickness_adjustment:
            raise ValueError(message)
        warnings.warn(message, RuntimeWarning, stacklevel=3)
        return None, _thickness_metadata(
            applied=False,
            reliable=False,
            warning_message=message,
            sample_thickness_mm=None,
            reference_thickness_mm=resolved_reference_mm,
            reference_source=reference_source,
        )

    sample_thickness_mm = _finite_float(row[sample_thickness_column])
    if sample_thickness_mm is None:
        message = f"Invalid thickness value in column: {sample_thickness_column}"
        if require_thickness_adjustment:
            raise ValueError(message)
        warnings.warn(message, RuntimeWarning, stacklevel=3)
        return None, _thickness_metadata(
            applied=False,
            reliable=False,
            warning_message=message,
            sample_thickness_mm=None,
            reference_thickness_mm=resolved_reference_mm,
            reference_source=reference_source,
        )

    return sample_thickness_mm, _thickness_metadata(
        applied=True,
        reliable=True,
        warning_message="",
        sample_thickness_mm=float(sample_thickness_mm),
        reference_thickness_mm=resolved_reference_mm,
        reference_source=reference_source,
    )


def _finite_float(value: Any) -> float | None:
    numeric = pd.to_numeric(pd.Series([value]), errors="coerce").iloc[0]
    return float(numeric) if np.isfinite(numeric) else None


def _coerce_integration_mask(row_mask: Any, image_shape: tuple[int, int]) -> np.ndarray:
    """Accept either a pyFAI image mask or Nx2 faulty-pixel coordinates."""
    mask = np.asarray(row_mask)
    if mask.size == 0:
        return create_mask([], image_shape)
    if mask.ndim == 2 and mask.shape == image_shape:
        return mask
    if mask.ndim == 2 and mask.shape[1] == 2:
        return create_mask(mask, image_shape)
    if mask.ndim == 1 and mask.size % 2 == 0:
        return create_mask(mask.reshape(-1, 2), image_shape)
    raise ValueError("mask_column must contain a 2D image mask or Nx2 pixel coordinates.")


def _perform_azimuthal_integration_with_metadata(
    row: pd.Series,
    *,
    column: str = "measurement_data",
    npt: int = 100,
    npt_azimuthal: int = 360,
    mask: np.ndarray | None = None,
    mask_column: str | None = None,
    mode: str = "1D",
    calibration_mode: str = "dataframe",
    error_model: str | None = None,
    thickness_adjustment: bool = True,
    require_thickness_adjustment: bool = True,
    thickness_reference_mm: float | None = None,
    thickness_reference_column: str | None = None,
    sample_thickness_column: str = "sample_thickness_mm",
):
    """Integrate one detector image and return a structured internal result."""
    data = np.asarray(row[column])
    row_mask = row.get(mask_column) if mask_column is not None else None
    mask_source = "none"
    if row_mask is not None:
        mask = _coerce_integration_mask(row_mask, data.shape)
        mask_source = mask_column or "row"
    elif mask is not None:
        mask = np.asarray(mask)
        mask_source = "static"
    mask_pixels = int(np.sum(mask.astype(bool))) if mask is not None else 0

    radial_range = row.get("interpolation_q_range")
    azimuth_range = row.get("azimuthal_range")
    sample_thickness, thickness_meta = _resolve_thickness(
        row,
        thickness_adjustment=thickness_adjustment,
        require_thickness_adjustment=require_thickness_adjustment,
        sample_thickness_column=sample_thickness_column,
        thickness_reference_mm=thickness_reference_mm,
        thickness_reference_column=thickness_reference_column,
    )

    if calibration_mode == "dataframe":
        sample_distance_mm = float(row["calculated_distance"]) * 1e3
        adjusted_distance_m = None
        if sample_thickness is not None:
            sample_distance_mm -= 0.5 * (
                sample_thickness - float(thickness_meta["thickness_reference_mm"])
            )
            adjusted_distance_m = sample_distance_mm * 1e-3
        ai = _integrator_from_dataframe(
            float(row["pixel_size"]) * 1e-6,
            float(row["center"][1]),
            float(row["center"][0]),
            float(row["wavelength"]) * 10.0,
            sample_distance_mm,
        )
        if adjusted_distance_m is not None:
            thickness_meta["thickness_adjusted_distance_m"] = float(adjusted_distance_m)
    elif calibration_mode == "poni":
        poni_text = str(row["ponifile"])
        ai = _copy_integrator_from_poni_text(poni_text)
        if sample_thickness is not None:
            adjusted_distance_m = _adjust_integrator_distance(
                ai,
                sample_thickness,
                float(thickness_meta["thickness_reference_mm"]),
            )
            thickness_meta["thickness_adjusted_distance_m"] = float(adjusted_distance_m)
    else:
        raise ValueError("calibration_mode must be 'dataframe' or 'poni'")

    if mode == "1D":
        result = ai.integrate1d(
            data,
            npt,
            radial_range=radial_range,
            azimuth_range=azimuth_range,
            mask=mask,
            error_model=error_model,
        )
        if isinstance(result, tuple):
            radial, intensity = result[0], result[1]
            sigma = result[2] if len(result) > 2 else None
        else:
            radial = result.radial
            intensity = result.intensity
            sigma = getattr(result, "sigma", None)
        metadata = {
            **thickness_meta,
            "azimuthal_mask_source": mask_source,
            "azimuthal_mask_pixels": mask_pixels,
            "azimuthal_npt": int(npt),
            "azimuthal_npt_azimuthal": None,
            "azimuthal_mode": "1D",
            "azimuthal_error_model": error_model,
            "azimuthal_radial_range": radial_range,
            "azimuthal_range": azimuth_range,
        }
        return _RadialIntegrationResult(
            q=np.asarray(radial),
            intensity=np.asarray(intensity),
            sigma=None if sigma is None else np.asarray(sigma),
            distance_m=float(ai.dist),
            metadata=metadata,
        )

    if mode == "2D":
        result = ai.integrate2d(
            data,
            npt,
            int(npt_azimuthal),
            radial_range=radial_range,
            azimuth_range=azimuth_range,
            mask=mask,
            error_model=error_model,
        )
        if all(
            hasattr(result, name) for name in ("intensity", "radial", "azimuthal")
        ):
            intensity = result.intensity
            radial = result.radial
            azimuthal = result.azimuthal
            sigma = getattr(result, "sigma", None)
            sum_variance = getattr(result, "sum_variance", None)
            count = getattr(result, "count", None)
            result_error_model = getattr(result, "error_model", None) or error_model
            result_unit = getattr(result, "unit", None)
            result_method = getattr(result, "method", None)
            result_metadata = getattr(result, "metadata", None)
        else:
            intensity, radial, azimuthal = result[0], result[1], result[2]
            sigma = result[3] if len(result) > 3 else None
            sum_variance = None
            count = None
            result_error_model = error_model
            result_unit = None
            result_method = None
            result_metadata = None
        metadata = {
            **thickness_meta,
            "azimuthal_mask_source": mask_source,
            "azimuthal_mask_pixels": mask_pixels,
            "azimuthal_npt": int(npt),
            "azimuthal_npt_azimuthal": int(npt_azimuthal),
            "azimuthal_mode": "2D",
            "azimuthal_error_model": error_model,
            "azimuthal_radial_range": radial_range,
            "azimuthal_range": azimuth_range,
            "pyfai_unit": None if result_unit is None else str(result_unit),
            "pyfai_method": None if result_method is None else str(result_method),
            "pyfai_metadata": result_metadata,
        }
        return PolarCakeResult(
            intensity=np.asarray(intensity),
            q=np.asarray(radial),
            azimuth=np.asarray(azimuthal),
            sigma=None if sigma is None else np.asarray(sigma),
            sum_variance=(
                None if sum_variance is None else np.asarray(sum_variance)
            ),
            count=None if count is None else np.asarray(count),
            error_model=result_error_model,
            distance_m=float(ai.dist),
            metadata=metadata,
        )

    raise ValueError("mode must be '1D' or '2D'")


def perform_azimuthal_integration(
    row: pd.Series,
    *,
    column: str = "measurement_data",
    npt: int = 100,
    npt_azimuthal: int = 360,
    mask: np.ndarray | None = None,
    mask_column: str | None = None,
    mode: str = "1D",
    calibration_mode: str = "dataframe",
    error_model: str | None = None,
    thickness_adjustment: bool = True,
    require_thickness_adjustment: bool = True,
    thickness_reference_mm: float | None = None,
    thickness_reference_column: str | None = None,
    sample_thickness_column: str = "sample_thickness_mm",
):
    """Integrate one detector image into one 1D or 2D pyFAI profile."""
    result = _perform_azimuthal_integration_with_metadata(
        row,
        column=column,
        npt=npt,
        npt_azimuthal=npt_azimuthal,
        mask=mask,
        mask_column=mask_column,
        mode=mode,
        calibration_mode=calibration_mode,
        error_model=error_model,
        thickness_adjustment=thickness_adjustment,
        require_thickness_adjustment=require_thickness_adjustment,
        thickness_reference_mm=thickness_reference_mm,
        thickness_reference_column=thickness_reference_column,
        sample_thickness_column=sample_thickness_column,
    )
    if isinstance(result, PolarCakeResult):
        return result.q, result.intensity, result.azimuth, result.distance_m
    return result.q, result.intensity, result.sigma, result.distance_m


def perform_polar_cake_integration(
    row: pd.Series,
    *,
    column: str = "measurement_data",
    npt: int = 100,
    npt_azimuthal: int = 360,
    mask: np.ndarray | None = None,
    mask_column: str | None = None,
    calibration_mode: str = "dataframe",
    error_model: str | None = None,
    thickness_adjustment: bool = True,
    require_thickness_adjustment: bool = True,
    thickness_reference_mm: float | None = None,
    thickness_reference_column: str | None = None,
    sample_thickness_column: str = "sample_thickness_mm",
) -> PolarCakeResult:
    """Integrate one detector image into a structured 2D polar cake."""
    result = _perform_azimuthal_integration_with_metadata(
        row,
        column=column,
        npt=npt,
        npt_azimuthal=npt_azimuthal,
        mask=mask,
        mask_column=mask_column,
        mode="2D",
        calibration_mode=calibration_mode,
        error_model=error_model,
        thickness_adjustment=thickness_adjustment,
        require_thickness_adjustment=require_thickness_adjustment,
        thickness_reference_mm=thickness_reference_mm,
        thickness_reference_column=thickness_reference_column,
        sample_thickness_column=sample_thickness_column,
    )
    if not isinstance(result, PolarCakeResult):
        raise RuntimeError("Expected a 2D polar-cake integration result.")
    return result


@dataclass
class AzimuthalIntegration(TransformerMixin, BaseEstimator):
    """Sklearn transformer for simple row-wise pyFAI azimuthal integration."""

    column: str = "measurement_data"
    output_column: str = "radial_profile_data"
    q_range_column: str = "q_range"
    sigma_column: str = "radial_profile_sigma"
    azimuth_column: str = "azimuthal_positions"
    sum_variance_column: str = "polar_cake_sum_variance"
    count_column: str = "polar_cake_count"
    npt: int = 100
    npt_azimuthal: int = 360
    mode: str = "1D"
    calibration_mode: str = "dataframe"
    faulty_pixels: list[tuple[int, int]] | None = None
    mask: np.ndarray | None = None
    mask_column: str | None = None
    error_model: str | None = None
    thickness_adjustment: bool = True
    require_thickness_adjustment: bool = True
    thickness_reference_mm: float | None = None
    thickness_reference_column: str | None = None
    sample_thickness_column: str = "sample_thickness_mm"

    def fit(self, X: pd.DataFrame, y=None):
        _ = X
        _ = y
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = X.copy()
        sample_thickness_column = self.sample_thickness_column
        thickness_reference_mm = self.thickness_reference_mm
        thickness_reference_column = self.thickness_reference_column
        if thickness_reference_mm is not None and not np.isscalar(
            thickness_reference_mm
        ):
            raise TypeError(
                "thickness_reference_mm must be a scalar constant. "
                "Use thickness_reference_column for row-level values."
            )

        mask = self.mask
        if mask is None and self.faulty_pixels is not None:
            mask = create_mask(self.faulty_pixels, np.asarray(out[self.column].iloc[0]).shape)

        results = out.apply(
            lambda row: _perform_azimuthal_integration_with_metadata(
                row,
                column=self.column,
                npt=self.npt,
                npt_azimuthal=self.npt_azimuthal,
                mask=mask,
                mask_column=self.mask_column,
                mode=self.mode,
                calibration_mode=self.calibration_mode,
                error_model=self.error_model,
                thickness_adjustment=self.thickness_adjustment,
                require_thickness_adjustment=self.require_thickness_adjustment,
                thickness_reference_mm=thickness_reference_mm,
                thickness_reference_column=thickness_reference_column,
                sample_thickness_column=sample_thickness_column,
            ),
            axis=1,
        )

        out[self.q_range_column] = [item.q for item in results]
        out[self.output_column] = [item.intensity for item in results]
        if self.mode == "1D":
            out[self.sigma_column] = [item.sigma for item in results]
        else:
            out[self.azimuth_column] = [item.azimuth for item in results]
            out[self.sigma_column] = [item.sigma for item in results]
            out[self.sum_variance_column] = [item.sum_variance for item in results]
            out[self.count_column] = [item.count for item in results]
        out["calculated_distance"] = [item.distance_m for item in results]
        metadata = [item.metadata for item in results]
        for key in metadata[0] if metadata else []:
            out[key] = [item.get(key) for item in metadata]
        return out
