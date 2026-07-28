"""Joblib artifacts for preprocessing outputs."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
import yaml


PREPROCESSING_ARTIFACT_KIND = "xrd_preprocessing_dataframe"
PREPROCESSING_ARTIFACT_VERSION = "0.2"
LEGACY_PREPROCESSING_ARTIFACT_VERSION = "0.1"
SUPPORTED_PREPROCESSING_ARTIFACT_VERSIONS = frozenset(
    {LEGACY_PREPROCESSING_ARTIFACT_VERSION, PREPROCESSING_ARTIFACT_VERSION}
)


def build_preprocessing_artifact(
    dataframe: pd.DataFrame,
    *,
    preprocessing_config_text: str | None = None,
    preprocessing_config: dict[str, Any] | None = None,
    resolved_pipeline_spec: dict[str, Any] | None = None,
    pipeline_fingerprint: str | None = None,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Create a v0.2 artifact with immutable executable pipeline identity.

    Pass a resolved preprocessing config or an explicit resolved pipeline spec.
    A raw YAML text is accepted when it contains a concrete `pipeline.steps`
    mapping. New artifacts never silently fall back to legacy v0.1 semantics.
    """
    parsed_config: dict[str, Any] | None = None
    if preprocessing_config_text is not None:
        parsed_config = yaml.safe_load(preprocessing_config_text)
        if not isinstance(parsed_config, dict):
            raise TypeError("preprocessing_config_text must contain a YAML mapping.")
    if preprocessing_config is not None and not isinstance(preprocessing_config, dict):
        raise TypeError("preprocessing_config must be a mapping.")

    from .pipeline import (
        canonical_pipeline_spec_json,
        pipeline_spec_sha256,
        resolve_pipeline_spec,
    )

    source_config = (
        preprocessing_config
        if preprocessing_config is not None
        else parsed_config
    )
    derived_spec = (
        resolve_pipeline_spec(source_config) if source_config is not None else None
    )
    if resolved_pipeline_spec is None:
        resolved_pipeline_spec = derived_spec
    elif not isinstance(resolved_pipeline_spec, dict):
        raise TypeError("resolved_pipeline_spec must be a mapping.")
    elif derived_spec is not None and (
        canonical_pipeline_spec_json(resolved_pipeline_spec)
        != canonical_pipeline_spec_json(derived_spec)
    ):
        raise ValueError(
            "resolved_pipeline_spec differs from preprocessing_config semantics."
        )
    if resolved_pipeline_spec is None:
        raise ValueError(
            "Preprocessing artifact v0.2 requires preprocessing_config or "
            "resolved_pipeline_spec."
        )

    calculated_fingerprint = pipeline_spec_sha256(resolved_pipeline_spec)
    if pipeline_fingerprint is not None and pipeline_fingerprint != calculated_fingerprint:
        raise ValueError(
            "pipeline_fingerprint differs from resolved_pipeline_spec fingerprint."
        )
    artifact = {
        "kind": PREPROCESSING_ARTIFACT_KIND,
        "version": PREPROCESSING_ARTIFACT_VERSION,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "dataframe": dataframe,
        "preprocessing_config_yaml": preprocessing_config_text,
        "resolved_pipeline_spec": resolved_pipeline_spec,
        "pipeline_fingerprint": calculated_fingerprint,
        "metadata": dict(metadata or {}),
    }
    return artifact


def save_preprocessing_artifact(
    dataframe: pd.DataFrame,
    output_path: str | Path,
    *,
    preprocessing_config_text: str | None = None,
    preprocessing_config: dict[str, Any] | None = None,
    resolved_pipeline_spec: dict[str, Any] | None = None,
    pipeline_fingerprint: str | None = None,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Write a preprocessing artifact joblib and return the written object."""
    artifact = build_preprocessing_artifact(
        dataframe,
        preprocessing_config_text=preprocessing_config_text,
        preprocessing_config=preprocessing_config,
        resolved_pipeline_spec=resolved_pipeline_spec,
        pipeline_fingerprint=pipeline_fingerprint,
        metadata=metadata,
    )
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, path)
    return artifact


def load_preprocessing_artifact(path: str | Path) -> dict[str, Any]:
    """Load and validate a v0.1 or v0.2 preprocessing artifact joblib."""
    obj = joblib.load(path)
    validate_preprocessing_artifact(obj)
    return obj


def validate_preprocessing_artifact(artifact: dict[str, Any]) -> None:
    """Validate artifact envelope and v0.2 semantic identity fields.

    Legacy v0.1 remains read-compatible. This validator does not mutate or
    migrate legacy artifacts because their executable pipeline identity was not
    stored at creation time.
    """
    if not isinstance(artifact, dict) or "dataframe" not in artifact:
        raise TypeError("Preprocessing joblib must contain an artifact dictionary.")
    if artifact.get("kind") != PREPROCESSING_ARTIFACT_KIND:
        raise ValueError(
            f"Preprocessing artifact kind must be {PREPROCESSING_ARTIFACT_KIND!r}."
        )
    version = artifact.get("version")
    if version not in SUPPORTED_PREPROCESSING_ARTIFACT_VERSIONS:
        raise ValueError(f"Unsupported preprocessing artifact version: {version!r}.")
    if version == LEGACY_PREPROCESSING_ARTIFACT_VERSION:
        return

    missing = [
        field
        for field in ("resolved_pipeline_spec", "pipeline_fingerprint")
        if field not in artifact
    ]
    if missing:
        raise ValueError(f"Preprocessing artifact v0.2 is missing fields: {missing}.")
    spec = artifact["resolved_pipeline_spec"]
    fingerprint = artifact["pipeline_fingerprint"]
    if not isinstance(spec, dict):
        raise TypeError("Preprocessing artifact v0.2 resolved_pipeline_spec must be a mapping.")
    if not isinstance(spec.get("spec_version"), str) or not isinstance(
        spec.get("steps"), list
    ):
        raise ValueError(
            "Preprocessing artifact v0.2 resolved_pipeline_spec must contain "
            "spec_version and steps."
        )
    if not isinstance(fingerprint, str):
        raise TypeError("Preprocessing artifact v0.2 pipeline_fingerprint must be a string.")
    from .pipeline import pipeline_spec_sha256

    if pipeline_spec_sha256(spec) != fingerprint:
        raise ValueError(
            "Preprocessing artifact v0.2 pipeline_fingerprint does not match "
            "resolved_pipeline_spec."
        )


def load_preprocessing_dataframe(path: str | Path) -> pd.DataFrame:
    """Load only the DataFrame from a preprocessing artifact joblib."""
    artifact = load_preprocessing_artifact(path)
    dataframe = artifact["dataframe"]
    if not isinstance(dataframe, pd.DataFrame):
        raise TypeError("Preprocessing artifact field 'dataframe' is not a DataFrame.")
    return dataframe
