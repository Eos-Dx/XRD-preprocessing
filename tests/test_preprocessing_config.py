from __future__ import annotations

from pathlib import Path

import pytest
import pandas as pd
import yaml

import xrd_preprocessing.config as config_module
from xrd_preprocessing import (
    DEFAULT_PREPROCESSING_CONFIG,
    H5SessionFilter,
    build_pipeline_from_config,
    available_preprocessing_configs,
    filter_h5_session_df,
    load_preprocessing_config,
    preprocessing_config_path,
    validate_preprocessing_config,
)


def test_bundled_preprocessing_template_contract():
    assert DEFAULT_PREPROCESSING_CONFIG in available_preprocessing_configs()
    path = preprocessing_config_path(DEFAULT_PREPROCESSING_CONFIG)
    assert path.name == DEFAULT_PREPROCESSING_CONFIG

    config = load_preprocessing_config()

    assert config["xrd_preprocessing"]["release_tag"] == "v0.1.9-beta"
    assert config["preprocessing"]["version"] == "0.1-template"
    assert config["raw_data"]["source"] == "gfrm"
    assert "io" in config
    assert config["raw_data"]["allowed_sources"] == ["gfrm"]
    assert config["integration"]["npt"] == 100
    assert config["snr"]["min_snr_db"] == 18.0
    assert config["filters"]["thickness"]["calibrant"]["column"] == (
        "calibrant_thickness_mm"
    )
    assert config["integration"]["thickness_correction"][
        "calibrant_thickness_column"
    ] == "calibrant_thickness_mm"
    assert config["filters"]["calibrant_thickness_range_mm"] == [2.0, 40.0]


def test_bundled_pipeline_preprocessing_template_contract():
    assert "preprocessing_pipeline_config_template.yaml" in available_preprocessing_configs()
    path = preprocessing_config_path("preprocessing_pipeline_config_template.yaml")
    assert path.name == "preprocessing_pipeline_config_template.yaml"

    config = load_preprocessing_config("preprocessing_pipeline_config_template.yaml")

    assert config["preprocessing"]["version"] == "0.1-pipeline-template"
    assert config["product_preprocessing"]["name"] == "product_preprocessing"
    assert "product_settings" in config
    assert config["filters"]["require_biopsy"] is False
    assert config["filters"]["biopsy_column"] == "biopsy"
    assert "quality_exclusions" in config["filters"]
    assert config["integration"]["npt"] == 100
    assert config["integration"]["thickness_correction"][
        "calibrant_thickness_column"
    ] == "calibrant_thickness_mm"
    assert config["snr"]["min_snr_db"] == 18.0
    assert config["pipeline"]["steps"][0]["name"] == "h5_to_df"
    assert config["pipeline"]["steps"][-1]["name"] == "keep_columns"

    pipeline = build_pipeline_from_config(config)
    assert pipeline.steps[0][0] == "h5_to_df"
    assert pipeline.steps[-1][0] == "keep_columns"


def test_preprocessing_config_validation_rejects_column_mismatch():
    config = load_preprocessing_config()
    config["filters"]["thickness"]["calibrant"]["column"] = "agbh_thickness_mm"

    with pytest.raises(ValueError, match="Calibrant-thickness"):
        validate_preprocessing_config(config)


def test_preprocessing_config_validation_accepts_pipeline_contract():
    config = load_preprocessing_config("preprocessing_pipeline_config_template.yaml")
    validate_preprocessing_config(config)


def test_preprocessing_config_can_extend_bundled_template():
    config = load_preprocessing_config(
        {
            "extends": "preprocessing_pipeline_config_template.yaml",
            "product_preprocessing": {
                "name": "example_product_preprocessing",
                "decision_unit": "specimenId",
            },
            "filters": {"require_biopsy": True},
            "product_settings": {
                "specimen_status_keep": ["BENIGN", "CANCER"],
                "min_measurements_per_specimen_after_snr": 1,
            },
        }
    )

    assert config["product_preprocessing"]["name"] == "example_product_preprocessing"
    assert config["filters"]["require_biopsy"] is True
    assert config["raw_data"]["source"] == "gfrm"
    assert config["integration"]["npt"] == 100


def test_preprocessing_config_can_extend_local_yaml(tmp_path: Path):
    base = load_preprocessing_config("preprocessing_pipeline_config_template.yaml")
    base["metadata"]["output_columns"] = ["patientId", "radial_profile_data"]
    base_path = tmp_path / "base.yaml"
    child_path = tmp_path / "minimal.yaml"
    base_path.write_text(yaml.safe_dump(base), encoding="utf-8")
    child_path.write_text(
        yaml.safe_dump(
            {
                "extends": "base.yaml",
                "io": {"output_joblib_path": "minimal.joblib"},
                "metadata": {"output_columns": ["patientId", "specimenId"]},
            }
        ),
        encoding="utf-8",
    )

    config = load_preprocessing_config(child_path)

    assert config["raw_data"]["source"] == "gfrm"
    assert config["metadata"]["output_columns"] == ["patientId", "specimenId"]
    assert config["io"]["output_joblib_path"] == "minimal.joblib"


def test_h5_session_filter_uses_fallback_when_primary_column_is_missing():
    frame = pd.DataFrame(
        {
            "started_at": ["2026-03-16T09:00:00", "2026-03-17T09:00:00"],
            "category": ["SAMPLE", "SAMPLE"],
        }
    )
    filters = [
        H5SessionFilter(
            column="linked_agbh_session_uid",
            op="not in",
            values=["bad-session"],
            fallback={
                "column": "started_at",
                "op": "date not in",
                "values": ["2026-03-16"],
            },
        )
    ]

    filtered = filter_h5_session_df(frame, filters=filters, session_category="SAMPLE")

    assert filtered["started_at"].tolist() == ["2026-03-17T09:00:00"]


def test_preprocessing_config_rejects_unknown_bundled_name_and_bad_mapping():
    with pytest.raises(FileNotFoundError, match="Unknown bundled preprocessing config"):
        preprocessing_config_path("missing.yaml")

    with pytest.raises(FileNotFoundError, match="Preprocessing config not found"):
        load_preprocessing_config("missing.yaml")

    with pytest.raises(TypeError, match="must be a mapping"):
        validate_preprocessing_config([])


def test_preprocessing_config_validation_rejects_missing_sections_and_raw_source():
    config = load_preprocessing_config()
    config.pop("raw_data")
    with pytest.raises(ValueError, match="Missing preprocessing config sections"):
        validate_preprocessing_config(config)

    config = load_preprocessing_config()
    config["raw_data"]["source"] = "bad"
    with pytest.raises(ValueError, match="must be included"):
        validate_preprocessing_config(config)


def test_preprocessing_config_validation_rejects_sample_column_mismatch():
    config = load_preprocessing_config()
    config["filters"]["thickness"]["sample"]["column"] = "wrong_thickness"

    with pytest.raises(ValueError, match="Sample-thickness"):
        validate_preprocessing_config(config)


def test_preprocessing_config_contract_rejects_unlisted_source_and_bad_ranges():
    config = load_preprocessing_config("preprocessing_pipeline_config_template.yaml")
    config["raw_data"]["source"] = "npy"
    with pytest.raises(ValueError, match="must be included"):
        validate_preprocessing_config(config)

    config = load_preprocessing_config("preprocessing_pipeline_config_template.yaml")
    config["integration"]["thickness_correction"]["calibrant_thickness_range_mm"] = [
        10.0,
        40.0,
    ]
    with pytest.raises(ValueError, match="differs from integration thickness range"):
        validate_preprocessing_config(config)

    config = load_preprocessing_config("preprocessing_pipeline_config_template.yaml")
    config["filters"]["calibrant_thickness_range_mm"] = [1.0, 40.0]
    config["integration"]["thickness_correction"]["calibrant_thickness_range_mm"] = [
        1.0,
        40.0,
    ]
    with pytest.raises(ValueError, match="within 2.0 to 40.0 mm"):
        validate_preprocessing_config(config)

    config = load_preprocessing_config("preprocessing_pipeline_config_template.yaml")
    config["filters"]["thickness"]["calibrant"]["min_mm"] = 10.0
    with pytest.raises(ValueError, match="min/max differs"):
        validate_preprocessing_config(config)

    config = load_preprocessing_config("preprocessing_pipeline_config_template.yaml")
    config["integration"]["thickness_correction"]["enabled"] = False
    with pytest.raises(ValueError, match="thickness_correction.enabled"):
        validate_preprocessing_config(config)

    config = load_preprocessing_config("preprocessing_pipeline_config_template.yaml")
    config["snr"]["min_snr_db"] = 20.0
    validate_preprocessing_config(config)

    config["snr"]["min_snr_db"] = "not-a-number"
    with pytest.raises(ValueError, match="snr.min_snr_db must be numeric"):
        validate_preprocessing_config(config)


def test_preprocessing_config_contract_accepts_another_pipeline_order():
    config = load_preprocessing_config("preprocessing_pipeline_config_template.yaml")
    steps = config["pipeline"]["steps"]
    normalization_index = next(
        index for index, step in enumerate(steps) if step["name"] == "normalization"
    )
    normalization = steps.pop(normalization_index)
    snr_index = next(index for index, step in enumerate(steps) if step["name"] == "snr")
    steps.insert(snr_index, normalization)
    validate_preprocessing_config(config)
    pipeline = build_pipeline_from_config(config)
    assert [name for name, _ in pipeline.steps].index("normalization") < [
        name for name, _ in pipeline.steps
    ].index("snr")



def test_preprocessing_config_contract_requires_a_nonempty_pipeline():
    config = load_preprocessing_config("preprocessing_pipeline_config_template.yaml")
    config["pipeline"]["steps"] = []
    with pytest.raises(ValueError, match="requires pipeline.steps"):
        validate_preprocessing_config(config)


def test_preprocessing_config_extend_errors_and_path_edge(monkeypatch, tmp_path):
    child_path = tmp_path / "child.yaml"
    child_path.write_text("extends: missing.yaml\n", encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="Unknown preprocessing config template"):
        load_preprocessing_config(child_path)

    monkeypatch.setattr(
        config_module,
        "Path",
        lambda _source: (_ for _ in ()).throw(OSError("bad path")),
    )
    assert config_module._looks_like_existing_path("bad") is False


def test_preprocessing_config_rejects_cyclic_extends(tmp_path):
    first_path = tmp_path / "first.yaml"
    second_path = tmp_path / "second.yaml"
    first_path.write_text("extends: second.yaml\n", encoding="utf-8")
    second_path.write_text("extends: first.yaml\n", encoding="utf-8")

    with pytest.raises(ValueError, match="Cyclic preprocessing config extends"):
        load_preprocessing_config(first_path)


def test_preprocessing_config_rejects_direct_self_cycle(tmp_path):
    config_path = tmp_path / "self.yaml"
    config_path.write_text("extends: self.yaml\n", encoding="utf-8")

    with pytest.raises(ValueError, match=r"self\.yaml.*self\.yaml"):
        load_preprocessing_config(config_path)


def test_preprocessing_config_reports_three_file_cycle(tmp_path):
    first_path = tmp_path / "first.yaml"
    second_path = tmp_path / "second.yaml"
    third_path = tmp_path / "third.yaml"
    first_path.write_text("extends: second.yaml\n", encoding="utf-8")
    second_path.write_text("extends: third.yaml\n", encoding="utf-8")
    third_path.write_text("extends: first.yaml\n", encoding="utf-8")

    with pytest.raises(ValueError) as exc_info:
        load_preprocessing_config(first_path)

    message = str(exc_info.value)
    assert "second.yaml" in message
    assert "third.yaml" in message
    assert "first.yaml" in message


def test_preprocessing_config_allows_repeated_noncyclic_base(tmp_path):
    config_path = tmp_path / "repeated.yaml"
    config_path.write_text(
        "extends:\n"
        "- preprocessing_pipeline_config_template.yaml\n"
        "- preprocessing_pipeline_config_template.yaml\n",
        encoding="utf-8",
    )

    config = load_preprocessing_config(config_path)

    assert config["pipeline"]["steps"]
