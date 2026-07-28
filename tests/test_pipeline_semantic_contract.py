from __future__ import annotations

from copy import deepcopy

import pytest

from xrd_preprocessing import (
    build_pipeline_steps_from_config,
    canonical_pipeline_spec_json,
    pipeline_spec_sha256,
    resolve_pipeline_spec,
)


def _config() -> dict:
    return {
        "flags": {"include_filter": True, "include_step": True},
        "columns": ["patientId", "radial_profile_data"],
        "pipeline": {
            "steps": [
                {
                    "name": "source",
                    "transformer": "H5ToDataFrameTransformer",
                    "enabled": {"$ref": "flags.include_step"},
                    "params": {
                        "h5_filters": [
                            {
                                "enabled": {"$ref": "flags.include_filter"},
                                "column": "biopsy",
                                "op": "==",
                                "value": True,
                            },
                            {
                                "column": "specimen_status",
                                "op": "in",
                                "values": ["BENIGN", "CANCER"],
                            },
                        ]
                    },
                },
                {
                    "name": "keep_columns",
                    "transformer": "KeepColumnsTransformer",
                    "params": {"columns": {"$ref": "columns"}},
                },
            ]
        },
    }


def test_resolved_pipeline_spec_is_executable_semantics():
    config = _config()

    spec = resolve_pipeline_spec(config)
    steps = build_pipeline_steps_from_config(config)

    assert spec == {
        "spec_version": "xrd_preprocessing.pipeline_spec.v1",
        "steps": [
            {
                "name": "source",
                "transformer": "H5ToDataFrameTransformer",
                "params": {
                    "h5_filters": [
                        {"column": "biopsy", "op": "==", "value": True},
                        {
                            "column": "specimen_status",
                            "op": "in",
                            "values": ["BENIGN", "CANCER"],
                        },
                    ]
                },
            },
            {
                "name": "keep_columns",
                "transformer": "KeepColumnsTransformer",
                "params": {"columns": ["patientId", "radial_profile_data"]},
            },
        ],
    }
    assert [name for name, _ in steps] == ["source", "keep_columns"]


def test_pipeline_spec_canonical_json_ignores_mapping_order():
    config_a = _config()
    config_b = {
        "pipeline": deepcopy(config_a["pipeline"]),
        "columns": deepcopy(config_a["columns"]),
        "flags": deepcopy(config_a["flags"]),
    }

    spec_a = resolve_pipeline_spec(config_a)
    spec_b = resolve_pipeline_spec(config_b)

    assert canonical_pipeline_spec_json(spec_a) == canonical_pipeline_spec_json(spec_b)
    assert pipeline_spec_sha256(spec_a) == pipeline_spec_sha256(spec_b)


def test_pipeline_spec_fingerprint_changes_for_resolved_semantic_change():
    baseline = resolve_pipeline_spec(_config())
    changed_config = _config()
    changed_config["pipeline"]["steps"][1]["params"]["columns"] = ["patientId"]
    changed = resolve_pipeline_spec(changed_config)

    assert pipeline_spec_sha256(baseline) != pipeline_spec_sha256(changed)


@pytest.mark.parametrize("invalid_enabled", ["false", "true", 0, 1, 0.0, 1.0, None])
def test_pipeline_step_enabled_requires_boolean(invalid_enabled):
    config = _config()
    config["pipeline"]["steps"][0]["enabled"] = invalid_enabled

    with pytest.raises(TypeError, match=r"pipeline\.steps\[0\]\.enabled must resolve to a boolean"):
        resolve_pipeline_spec(config)


def test_pipeline_step_enabled_ref_requires_boolean():
    config = _config()
    config["flags"]["include_step"] = "false"

    with pytest.raises(TypeError, match=r"pipeline\.steps\[0\]\.enabled must resolve to a boolean"):
        resolve_pipeline_spec(config)


@pytest.mark.parametrize("invalid_enabled", ["false", 0, 1])
def test_nested_enabled_requires_boolean(invalid_enabled):
    config = _config()
    config["pipeline"]["steps"][0]["params"]["h5_filters"][0]["enabled"] = (
        invalid_enabled
    )

    with pytest.raises(
        TypeError,
        match=r"pipeline\.steps\[0\]\.params\.h5_filters\[0\]\.enabled must resolve to a boolean",
    ):
        resolve_pipeline_spec(config)
