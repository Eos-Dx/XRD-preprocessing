"""Private PONI geometry evaluation with audit-only status fields."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .azimuthal import estimate_poni_q_range_nm_inv


@dataclass(frozen=True)
class PoniGeometry:
    """PONI q-range values and a non-invasive parsing audit."""

    q_min_nm_inv: float
    q_max_nm_inv: float
    calculated_distance_m: float
    status: str
    error_code: str | None
    error: str | None


def poni_geometry(poni_text: str | None) -> PoniGeometry:
    """Calculate PONI geometry without changing missing/invalid selection behavior."""
    if poni_text is None:
        return PoniGeometry(
            np.nan,
            np.nan,
            np.nan,
            "missing",
            "missing_poni",
            None,
        )
    try:
        q_min, q_max, distance_m = estimate_poni_q_range_nm_inv(str(poni_text))
    except Exception as exc:
        return PoniGeometry(
            np.nan,
            np.nan,
            np.nan,
            "invalid",
            "geometry_parse_failed",
            f"{type(exc).__name__}: {exc}",
        )
    return PoniGeometry(q_min, q_max, distance_m, "valid", None, None)


def poni_geometry_audit_fields(poni_text: str | None) -> dict[str, object]:
    """Return audit-only PONI parsing fields for a session or measurement row."""
    result = poni_geometry(poni_text)
    return {
        "poni_geometry_status": result.status,
        "poni_geometry_error_code": result.error_code,
        "poni_geometry_error": result.error,
    }


def _poni_q_range_or_nan(poni_text: str) -> tuple[float, float, float]:
    """Compatibility helper retaining the historical numeric-only result."""
    result = poni_geometry(poni_text)
    return result.q_min_nm_inv, result.q_max_nm_inv, result.calculated_distance_m
