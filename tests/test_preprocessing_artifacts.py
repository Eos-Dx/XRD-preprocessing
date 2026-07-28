from __future__ import annotations

import joblib
import pandas as pd
import pytest
import yaml

from xrd_preprocessing import (
    PREPROCESSING_ARTIFACT_KIND,
    build_preprocessing_artifact,
    load_preprocessing_artifact,
    pipeline_spec_sha256,
    resolve_pipeline_spec,
    save_preprocessing_artifact,
    validate_preprocessing_artifact,
)


def _config() -> dict:
    return {
        "pipeline": {
            "steps": [
                {
                    "name": "keep_columns",
                    "transformer": "KeepColumnsTransformer",
                    "params": {"columns": ["measurementId", "radial_profile_data"]},
                }
            ]
        }
    }


def test_build_preprocessing_artifact_v02_records_resolved_pipeline_identity():
    config = _config()
    dataframe = pd.DataFrame({"measurementId": ["m1"]})

    artifact = build_preprocessing_artifact(
        dataframe,
        preprocessing_config=config,
        preprocessing_config_text=yaml.safe_dump(config, sort_keys=False),
    )

    assert artifact["kind"] == PREPROCESSING_ARTIFACT_KIND
    assert artifact["version"] == "0.2"
    assert artifact["resolved_pipeline_spec"] == resolve_pipeline_spec(config)
    assert artifact["pipeline_fingerprint"] == pipeline_spec_sha256(
        artifact["resolved_pipeline_spec"]
    )


def test_save_and_load_preprocessing_artifact_v02(tmp_path):
    path = tmp_path / "artifact.joblib"
    config = _config()

    saved = save_preprocessing_artifact(
        pd.DataFrame({"measurementId": ["m1"]}),
        path,
        preprocessing_config=config,
    )
    loaded = load_preprocessing_artifact(path)

    assert loaded["pipeline_fingerprint"] == saved["pipeline_fingerprint"]
    assert loaded["version"] == "0.2"


def test_build_preprocessing_artifact_accepts_explicit_resolved_spec():
    spec = resolve_pipeline_spec(_config())

    artifact = build_preprocessing_artifact(
        pd.DataFrame({"measurementId": ["m1"]}),
        resolved_pipeline_spec=spec,
    )

    assert artifact["resolved_pipeline_spec"] == spec
    assert artifact["pipeline_fingerprint"] == pipeline_spec_sha256(spec)


def test_loader_remains_read_compatible_with_v01(tmp_path):
    path = tmp_path / "legacy.joblib"
    legacy = {
        "kind": PREPROCESSING_ARTIFACT_KIND,
        "version": "0.1",
        "dataframe": pd.DataFrame({"measurementId": ["m1"]}),
        "preprocessing_config_yaml": None,
        "metadata": {},
    }
    joblib.dump(legacy, path)

    loaded = load_preprocessing_artifact(path)

    assert loaded is not legacy
    assert loaded["version"] == "0.1"
    assert "resolved_pipeline_spec" not in loaded


def test_new_artifact_requires_pipeline_identity():
    with pytest.raises(
        ValueError, match="requires preprocessing_config or resolved_pipeline_spec"
    ):
        build_preprocessing_artifact(pd.DataFrame({"measurementId": ["m1"]}))


def test_v02_validation_rejects_missing_or_inconsistent_identity():
    artifact = build_preprocessing_artifact(
        pd.DataFrame({"measurementId": ["m1"]}),
        preprocessing_config=_config(),
    )
    missing = dict(artifact)
    del missing["pipeline_fingerprint"]
    with pytest.raises(ValueError, match="missing fields"):
        validate_preprocessing_artifact(missing)

    tampered = dict(artifact)
    tampered["pipeline_fingerprint"] = "0" * 64
    with pytest.raises(ValueError, match="does not match"):
        validate_preprocessing_artifact(tampered)

    malformed_spec = dict(artifact)
    malformed_spec["resolved_pipeline_spec"] = {}
    malformed_spec["pipeline_fingerprint"] = pipeline_spec_sha256({})
    with pytest.raises(ValueError, match="must contain spec_version and steps"):
        validate_preprocessing_artifact(malformed_spec)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("kind", "other", "kind must be"),
        ("version", "3.0", "Unsupported preprocessing artifact version"),
    ],
)
def test_artifact_validation_checks_kind_and_version(field, value, message):
    artifact = build_preprocessing_artifact(
        pd.DataFrame({"measurementId": ["m1"]}),
        preprocessing_config=_config(),
    )
    artifact[field] = value

    with pytest.raises(ValueError, match=message):
        validate_preprocessing_artifact(artifact)
