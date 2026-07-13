"""Preprocessing YAML config loading and validation."""

from __future__ import annotations

from copy import deepcopy
from importlib.resources import files
from pathlib import Path
from typing import Any

import yaml


DEFAULT_PREPROCESSING_CONFIG = "preprocessing_config_template.yaml"
PREPROCESSING_CONFIG_PACKAGE = "xrd_preprocessing.configs"
REQUIRED_PREPROCESSING_CONFIG_SECTIONS = (
    "raw_data",
    "metadata",
    "filters",
    "labels",
    "integration",
    "snr",
    "normalization",
    "profile_gate",
)
REQUIRED_COMBINED_BRANCH_SECTIONS = ("one_to_many", "one_to_one")
REQUIRED_BRANCH_SPECIFIC_SECTIONS = ("branch_settings",)

# Concrete product branch YAMLs use this ordered transformer route. Steps can
# be disabled only where their YAML entry explicitly supports it; they cannot
# be removed or reordered because that changes the preprocessing contract.
CANONICAL_BRANCH_PIPELINE = (
    ("h5_to_df", "H5ToDataFrameTransformer"),
    ("product_columns", "ProductColumnBuilder"),
    ("q_range_filter", "ColumnValueFilter"),
    ("position_filter", "ColumnValueFilter"),
    ("sample_thickness_filter", "ColumnValueFilter"),
    ("calibrant_thickness_filter", "ColumnValueFilter"),
    ("biopsy_filter", "ColumnValueFilter"),
    ("patient_biopsy_filter", "GroupValueFilter"),
    ("specimen_status_filter", "ColumnValueFilter"),
    ("product_status_filter", "ProductStatusGroupFilter"),
    ("paired_patient_filter", "PairedGroupFilter"),
    ("faulty_pixels", "FaultyPixelDetector"),
    ("interpolation_q_range", "ConstantQRangeTransformer"),
    ("azimuthal_integration", "AzimuthalIntegration"),
    ("snr", "SNRTransformer"),
    ("snr_filter", "SNRFilter"),
    ("specimen_validity", "PatientSpecimenValidityFilter"),
    ("normalization", "QRangeValueNormalizer"),
    ("profile_gate", "RadialProfileValueFilter"),
    ("keep_columns", "KeepColumnsTransformer"),
)


def available_preprocessing_configs() -> list[str]:
    """Return bundled preprocessing config contract names."""
    root = files(PREPROCESSING_CONFIG_PACKAGE)
    return sorted(item.name for item in root.iterdir() if item.name.endswith(".yaml"))


def preprocessing_config_path(name: str = DEFAULT_PREPROCESSING_CONFIG) -> Path:
    """Return filesystem path to a bundled preprocessing config contract."""
    resource = files(PREPROCESSING_CONFIG_PACKAGE).joinpath(name)
    if not resource.is_file():
        raise FileNotFoundError(f"Unknown bundled preprocessing config: {name}")
    return Path(str(resource))


def load_preprocessing_config(source: str | Path | dict[str, Any] | None = None) -> dict:
    """Load a preprocessing YAML config from path, bundled name, or mapping."""
    if source is None:
        source = DEFAULT_PREPROCESSING_CONFIG
    source_path: Path | None = None
    if isinstance(source, dict):
        config = deepcopy(source)
    elif _looks_like_existing_path(source):
        source_path = Path(source)
        config = yaml.safe_load(source_path.read_text(encoding="utf-8"))
    else:
        name = str(source)
        resource = files(PREPROCESSING_CONFIG_PACKAGE).joinpath(name)
        if not resource.is_file():
            raise FileNotFoundError(f"Preprocessing config not found: {source}")
        config = yaml.safe_load(resource.read_text(encoding="utf-8"))
    config = _resolve_extends(config, source_path=source_path)
    validate_preprocessing_config(config)
    return config


def validate_preprocessing_config(config: dict[str, Any]) -> None:
    """Validate the minimal preprocessing config contract structure."""
    if not isinstance(config, dict):
        raise TypeError("Preprocessing config must be a mapping.")
    missing = [
        section
        for section in REQUIRED_PREPROCESSING_CONFIG_SECTIONS
        if section not in config
    ]
    if missing:
        raise ValueError(f"Missing preprocessing config sections: {missing}")
    has_combined_branches = all(
        section in config for section in REQUIRED_COMBINED_BRANCH_SECTIONS
    )
    has_branch_specific = all(
        section in config for section in REQUIRED_BRANCH_SPECIFIC_SECTIONS
    )
    if not has_combined_branches and not has_branch_specific:
        raise ValueError(
            "Missing preprocessing branch contract: provide one_to_one/one_to_many "
            "or branch_settings."
        )
    if has_branch_specific:
        branch = config.get("aramis_preprocessing", {}).get("branch")
        if branch is not None and branch not in {"one_to_one", "one_to_many"}:
            raise ValueError(f"Unknown branch-specific preprocessing branch: {branch}")

    is_concrete_branch = "aramis_preprocessing" in config and has_branch_specific
    if is_concrete_branch:
        _validate_canonical_branch_pipeline(config)

    source = str(config["raw_data"].get("source", "")).lower()
    allowed = {str(item).lower() for item in config["raw_data"].get("allowed_sources", [])}
    if source != "gfrm":
        raise ValueError("raw_data.source must be 'gfrm' for this preprocessing contract.")
    if allowed != {"gfrm"}:
        raise ValueError("raw_data.allowed_sources must be exactly ['gfrm'].")
    thickness = config["integration"].get("thickness_correction", {})
    filters = config["filters"].get("thickness", {})
    sample_filter = filters.get("sample", {})
    calibrant_filter = filters.get("calibrant", {})
    if sample_filter.get("column") not in {
        None,
        thickness.get("sample_thickness_column"),
    }:
        raise ValueError("Sample-thickness filter column differs from integration column.")
    if calibrant_filter.get("column") not in {
        None,
        thickness.get("calibrant_thickness_column"),
    }:
        raise ValueError(
            "Calibrant-thickness filter column differs from integration column."
        )
    if is_concrete_branch:
        _validate_calibrant_thickness_range(config["filters"], thickness)
        _validate_thickness_requirements(config["filters"], thickness)
        _validate_snr_config(config["snr"])


def _validate_canonical_branch_pipeline(config: dict[str, Any]) -> None:
    pipeline = config.get("pipeline")
    if not isinstance(pipeline, dict) or not isinstance(pipeline.get("steps"), list):
        raise ValueError("Concrete branch preprocessing config requires pipeline.steps.")

    steps = pipeline["steps"]
    expected_names = [name for name, _ in CANONICAL_BRANCH_PIPELINE]
    names = [str(step.get("name", "")) for step in steps if isinstance(step, dict)]
    if names != expected_names:
        raise ValueError(
            "pipeline.steps must use the canonical preprocessing order: "
            + " -> ".join(expected_names)
        )
    for step, (name, transformer) in zip(steps, CANONICAL_BRANCH_PIPELINE, strict=True):
        if not isinstance(step, dict) or step.get("transformer") != transformer:
            raise ValueError(
                f"pipeline step {name!r} must use transformer {transformer!r}."
            )


def _validate_calibrant_thickness_range(
    filters: dict[str, Any],
    thickness: dict[str, Any],
) -> None:
    filter_range = filters.get("calibrant_thickness_range_mm")
    integration_range = thickness.get("calibrant_thickness_range_mm")
    if filter_range != integration_range:
        raise ValueError(
            "filters.calibrant_thickness_range_mm differs from integration thickness range."
        )
    if not isinstance(filter_range, list) or len(filter_range) != 2:
        raise ValueError("calibrant thickness range must be [min_mm, max_mm].")
    lower, upper = (float(value) for value in filter_range)
    if lower < 2.0 or upper > 40.0 or lower >= upper:
        raise ValueError("calibrant thickness range must stay within 2.0 to 40.0 mm.")

    calibrant_filter = filters.get("thickness", {}).get("calibrant", {})
    if [calibrant_filter.get("min_mm"), calibrant_filter.get("max_mm")] != filter_range:
        raise ValueError(
            "filters.thickness.calibrant min/max differs from calibrant thickness range."
        )


def _validate_thickness_requirements(
    filters: dict[str, Any],
    thickness: dict[str, Any],
) -> None:
    sample_filter = filters.get("thickness", {}).get("sample", {})
    calibrant_filter = filters.get("thickness", {}).get("calibrant", {})
    expected = (
        filters.get("require_sample_thickness_mm"),
        sample_filter.get("require"),
        thickness.get("require_sample_thickness"),
    )
    if expected != (True, True, True):
        raise ValueError("sample thickness must be required by filters and integration.")
    expected = (
        filters.get("require_calibrant_thickness_mm"),
        calibrant_filter.get("require"),
        thickness.get("require_calibrant_thickness"),
    )
    if expected != (True, True, True):
        raise ValueError("calibrant thickness must be required by filters and integration.")
    if thickness.get("enabled") is not True:
        raise ValueError("integration.thickness_correction.enabled must be true.")


def _validate_snr_config(snr: dict[str, Any]) -> None:
    if snr.get("method") != "poisson":
        raise ValueError("snr.method must be 'poisson'.")
    if float(snr.get("min_snr_db", 0.0)) != 18.0:
        raise ValueError("snr.min_snr_db must be 18.0 for this preprocessing contract.")


def _looks_like_existing_path(source: str | Path) -> bool:
    try:
        return Path(source).exists()
    except (OSError, TypeError, ValueError):
        return False


def _resolve_extends(
    config: dict[str, Any],
    *,
    source_path: Path | None = None,
) -> dict[str, Any]:
    base_names = config.get("extends")
    if base_names is None:
        return config
    if isinstance(base_names, str):
        base_names = [base_names]
    if not isinstance(base_names, list):
        raise TypeError("extends must be a string or a list of strings.")
    merged: dict[str, Any] = {}
    for base_name in base_names:
        base, base_path = _load_base_config(str(base_name), source_path=source_path)
        merged = _deep_merge(
            merged,
            _resolve_extends(base, source_path=base_path),
        )
    merged = _deep_merge(merged, {k: v for k, v in config.items() if k != "extends"})
    return merged


def _load_base_config(
    base_name: str,
    *,
    source_path: Path | None,
) -> tuple[dict[str, Any], Path | None]:
    if source_path is not None:
        candidate = (source_path.parent / base_name).resolve()
        if candidate.is_file():
            return yaml.safe_load(candidate.read_text(encoding="utf-8")), candidate
    resource = files(PREPROCESSING_CONFIG_PACKAGE).joinpath(base_name)
    if not resource.is_file():
        raise FileNotFoundError(f"Unknown preprocessing config template: {base_name}")
    return yaml.safe_load(resource.read_text(encoding="utf-8")), None


def _deep_merge(base: dict[str, Any], overlay: dict[str, Any]) -> dict[str, Any]:
    merged = deepcopy(base)
    for key, value in overlay.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = deepcopy(value)
    return merged
