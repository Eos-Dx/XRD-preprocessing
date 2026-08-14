from __future__ import annotations

from pathlib import Path
import subprocess
import tomllib

import yaml


ROOT = Path(__file__).parents[1]
PACKAGE_VERSION = "0.1.9b0"
RELEASE_TAG = "v0.1.9-beta"


def _yaml(path: str) -> dict:
    value = yaml.safe_load((ROOT / path).read_text(encoding="utf-8"))
    assert isinstance(value, dict)
    return value


def test_package_version_maps_to_current_release_tag():
    pyproject = tomllib.loads(
        (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    )
    assert pyproject["project"]["version"] == PACKAGE_VERSION
    assert PACKAGE_VERSION.replace("b0", "-beta") == RELEASE_TAG.removeprefix("v")

    tags = subprocess.check_output(
        ["git", "tag", "--list", RELEASE_TAG],
        cwd=ROOT,
        text=True,
    ).splitlines()
    assert RELEASE_TAG in tags


def test_bundled_templates_reference_current_release_tag():
    for filename in (
        "src/xrd_preprocessing/configs/preprocessing_config_template.yaml",
        "src/xrd_preprocessing/configs/preprocessing_pipeline_config_template.yaml",
    ):
        config = _yaml(filename)
        assert config["xrd_preprocessing"]["release_tag"] == RELEASE_TAG
        assert config["xrd_preprocessing"]["version"] == "local"


def test_bundled_template_contracts_keep_expected_versions():
    reusable = _yaml("src/xrd_preprocessing/configs/preprocessing_config_template.yaml")
    pipeline = _yaml(
        "src/xrd_preprocessing/configs/preprocessing_pipeline_config_template.yaml"
    )

    assert reusable["preprocessing"]["version"] == "0.1-template"
    assert pipeline["preprocessing"]["version"] == "0.1-pipeline-template"
    assert pipeline["product_preprocessing"]["product"] == "example_product"
