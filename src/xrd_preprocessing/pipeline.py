"""Build sklearn-style preprocessing pipelines from YAML config."""

from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from typing import Any

from sklearn.pipeline import Pipeline

from .azimuthal import AzimuthalIntegration
from .faulty_pixels import FaultyPixelDetector
from .filters import (
    ColumnValueFilter,
    GroupValueFilter,
    MetadataFilter,
    PatientFilter,
    PatientSpecimenValidityFilter,
    RadialProfileValueFilter,
    SNRFilter,
    SpecimenValidityFilter,
)
from .normalization import QRangeNormalizer, QRangeValueNormalizer
from .polar import PolarTransformer
from .polar_fb import PolarFBTransformer
from .polar_fb33 import PolarFB27Transformer, PolarFB33Transformer
from .snr import SNRTransformer
from .snapshots import RadialProfileSnapshot
from .transformers import (
    ConstantQRangeTransformer,
    DropColumnsTransformer,
    H5BlobDataFrameTransformer,
    H5MeasurementSetAuditTransformer,
    H5PoniGeometryCalculatorTransformer,
    H5SessionSelectorTransformer,
    H5ToDataFrameTransformer,
    JoblibWriterTransformer,
    KeepColumnsTransformer,
    PairedGroupFilter,
    ProductColumnBuilder,
    ProductStatusGroupFilter,
    RequiredColumnsTransformer,
    SimpleRadialProfileTransformer,
)


TRANSFORMER_REGISTRY = {
    "AzimuthalIntegration": AzimuthalIntegration,
    "ColumnValueFilter": ColumnValueFilter,
    "ConstantQRangeTransformer": ConstantQRangeTransformer,
    "DropColumnsTransformer": DropColumnsTransformer,
    "FaultyPixelDetector": FaultyPixelDetector,
    "GroupValueFilter": GroupValueFilter,
    "H5BlobDataFrameTransformer": H5BlobDataFrameTransformer,
    "H5MeasurementSetAuditTransformer": H5MeasurementSetAuditTransformer,
    "H5PoniGeometryCalculatorTransformer": H5PoniGeometryCalculatorTransformer,
    "H5SessionSelectorTransformer": H5SessionSelectorTransformer,
    "H5ToDataFrameTransformer": H5ToDataFrameTransformer,
    "JoblibWriterTransformer": JoblibWriterTransformer,
    "KeepColumnsTransformer": KeepColumnsTransformer,
    "MetadataFilter": MetadataFilter,
    "PairedGroupFilter": PairedGroupFilter,
    "PolarFB27Transformer": PolarFB27Transformer,
    "PolarFB33Transformer": PolarFB33Transformer,
    "PolarFBTransformer": PolarFBTransformer,
    "PolarTransformer": PolarTransformer,
    "PatientFilter": PatientFilter,
    "PatientSpecimenValidityFilter": PatientSpecimenValidityFilter,
    "ProductColumnBuilder": ProductColumnBuilder,
    "ProductStatusGroupFilter": ProductStatusGroupFilter,
    "QRangeNormalizer": QRangeNormalizer,
    "QRangeValueNormalizer": QRangeValueNormalizer,
    "RadialProfileSnapshot": RadialProfileSnapshot,
    "RadialProfileValueFilter": RadialProfileValueFilter,
    "RequiredColumnsTransformer": RequiredColumnsTransformer,
    "SimpleRadialProfileTransformer": SimpleRadialProfileTransformer,
    "SNRFilter": SNRFilter,
    "SNRTransformer": SNRTransformer,
    "SpecimenValidityFilter": SpecimenValidityFilter,
}

_DISABLED = object()
PIPELINE_SPEC_VERSION = "xrd_preprocessing.pipeline_spec.v1"


def transformer_registry() -> dict[str, type]:
    """Return the explicit transformer registry available to YAML pipelines."""
    return dict(TRANSFORMER_REGISTRY)


def build_pipeline_from_config(
    config: dict[str, Any],
    *,
    verbose: bool = False,
) -> Pipeline:
    """Build a sklearn Pipeline from `pipeline.steps` in a loaded config."""
    steps = build_pipeline_steps_from_config(config)
    return Pipeline(steps, verbose=verbose)


def build_pipeline_steps_from_config(config: dict[str, Any]) -> list[tuple[str, Any]]:
    """Build `(name, transformer)` tuples from the resolved pipeline specification."""
    resolved_spec = resolve_pipeline_spec(config)
    steps = []
    for step in resolved_spec["steps"]:
        transformer_name = step["transformer"]
        steps.append(
            (
                step["name"],
                TRANSFORMER_REGISTRY[transformer_name](**step["params"]),
            )
        )
    return steps


def resolve_pipeline_spec(config: dict[str, Any]) -> dict[str, Any]:
    """Resolve executable YAML pipeline semantics into a stable plain mapping.

    The result contains only enabled ordered steps with `$ref` and `$concat`
    expressions resolved. It is the canonical input for pipeline construction
    and for a product-level preprocessing fingerprint.
    """
    pipeline_config = config.get("pipeline", {})
    step_specs = pipeline_config.get("steps", [])
    if not step_specs:
        raise ValueError("Preprocessing config requires pipeline.steps.")
    steps: list[dict[str, Any]] = []
    seen_names: set[str] = set()
    for index, spec in enumerate(step_specs, start=1):
        if not isinstance(spec, dict):
            raise TypeError(f"Pipeline step {index} must be a mapping.")
        location = f"pipeline.steps[{index - 1}]"
        enabled = _resolve_enabled(spec.get("enabled", True), config, location)
        if not enabled:
            continue
        name = str(spec.get("name") or f"step_{index}")
        if name in seen_names:
            raise ValueError(f"Duplicate pipeline step name: {name!r}.")
        seen_names.add(name)
        transformer_name = spec.get("transformer")
        if not transformer_name:
            raise ValueError(f"Pipeline step {name!r} is missing transformer.")
        if transformer_name not in TRANSFORMER_REGISTRY:
            raise ValueError(f"Unknown pipeline transformer: {transformer_name!r}.")
        params = _resolve_refs(
            deepcopy(spec.get("params", {})),
            config,
            location=f"{location}.params",
        )
        steps.append(
            {
                "name": name,
                "transformer": transformer_name,
                "params": params,
            }
        )
    if not steps:
        raise ValueError("Preprocessing config has no enabled pipeline steps.")
    return {"spec_version": PIPELINE_SPEC_VERSION, "steps": steps}


def canonical_pipeline_spec_json(spec: dict[str, Any]) -> str:
    """Serialize a resolved pipeline specification deterministically as JSON."""
    return json.dumps(
        spec,
        allow_nan=False,
        ensure_ascii=True,
        separators=(",", ":"),
        sort_keys=True,
    )


def pipeline_spec_sha256(spec: dict[str, Any]) -> str:
    """Return the SHA-256 identity of a resolved pipeline specification."""
    canonical_json = canonical_pipeline_spec_json(spec)
    return hashlib.sha256(canonical_json.encode("utf-8")).hexdigest()


def _resolve_enabled(value: Any, config: dict[str, Any], location: str) -> bool:
    resolved = _resolve_refs(value, config, location=f"{location}.enabled")
    if type(resolved) is not bool:
        raise TypeError(f"{location}.enabled must resolve to a boolean.")
    return resolved


def _resolve_refs(value: Any, config: dict[str, Any], *, location: str = "config") -> Any:
    if isinstance(value, dict):
        if "enabled" in value:
            enabled = _resolve_enabled(value["enabled"], config, location)
            if not enabled:
                return _DISABLED
        if set(value) == {"$concat"}:
            concatenated: list[Any] = []
            for item in _resolve_refs(
                value["$concat"], config, location=f"{location}.$concat"
            ):
                if isinstance(item, list):
                    concatenated.extend(item)
                else:
                    concatenated.append(item)
            return concatenated
        if set(value) == {"$ref"}:
            return _config_ref(config, str(value["$ref"]))
        resolved = {
            key: _resolve_refs(item, config, location=f"{location}.{key}")
            for key, item in value.items()
            if key != "enabled"
        }
        return {key: item for key, item in resolved.items() if item is not _DISABLED}
    if isinstance(value, list):
        resolved_items = [
            _resolve_refs(item, config, location=f"{location}[{index}]")
            for index, item in enumerate(value)
        ]
        return [item for item in resolved_items if item is not _DISABLED]
    return value


def _config_ref(config: dict[str, Any], path: str) -> Any:
    current: Any = config
    traversed: list[str] = []
    try:
        for part in path.split("."):
            traversed.append(part)
            if isinstance(current, list):
                current = current[int(part)]
            else:
                current = current[part]
    except (KeyError, IndexError, TypeError, ValueError) as exc:
        location = ".".join(traversed)
        raise ValueError(
            f"Invalid config ref {path!r} at {location!r}."
        ) from exc
    return deepcopy(current)
