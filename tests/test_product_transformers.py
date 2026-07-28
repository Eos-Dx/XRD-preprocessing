from pathlib import Path

import pandas as pd
import pytest

from xrd_preprocessing import (
    ColumnValueFilter,
    ConstantQRangeTransformer,
    DropColumnsTransformer,
    H5BlobDataFrameTransformer,
    H5MeasurementSetAuditTransformer,
    H5SessionFilter,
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


def test_transformer_import_facades_match_public_api():
    import xrd_preprocessing.transformers as new_module

    assert new_module.H5ToDataFrameTransformer is H5ToDataFrameTransformer
    assert new_module.PairedGroupFilter is PairedGroupFilter
    assert new_module.ProductStatusGroupFilter is ProductStatusGroupFilter


def _fake_h5_reader(path, **kwargs):
    _fake_h5_reader.kwargs = kwargs
    calibration = pd.DataFrame({"cal_id": ["agbh_1"]})
    measurement = pd.DataFrame(
        {
            "id": [Path(path).name],
            "specimen_status": ["BENIGN"],
            "sample_thickness_mm": [11.0],
        }
    )
    measurement.attrs["dropped_missing_sample_thickness"] = 2
    return calibration, measurement


def test_h5_to_dataframe_transformer_returns_measurements_and_keeps_calibration():
    transformer = H5ToDataFrameTransformer(
        reader=_fake_h5_reader,
        measurement_filters=[{"column": "position", "op": "in", "values": ["P1"]}],
    )

    out = transformer.fit_transform("/tmp/synthetic.h5")

    assert out["id"].tolist() == ["synthetic.h5"]
    assert transformer.calibration_df_["cal_id"].tolist() == ["agbh_1"]
    assert transformer.stats_["measurement_rows"] == 1
    assert transformer.stats_["dropped_missing_sample_thickness"] == 2
    assert _fake_h5_reader.kwargs["measurement_filters"] == [
        {"column": "position", "op": "in", "values": ["P1"]}
    ]


def test_h5_selector_audit_and_reader_transformer_chain(monkeypatch):
    import xrd_preprocessing.transformers.h5 as h5_transformers

    session_rows = pd.DataFrame(
        {
            "session_path": ["/old", "/new"],
            "category": ["SAMPLE", "SAMPLE"],
            "started_at": ["2025-12-31", "2026-01-01"],
        }
    )
    measurement_rows = pd.DataFrame(
        {
            "session_path": ["/old", "/new"],
            "id": ["old", "new"],
        }
    )
    monkeypatch.setattr(
        h5_transformers,
        "list_h5_sessions",
        lambda _path: session_rows,
    )
    monkeypatch.setattr(
        h5_transformers,
        "list_h5_measurement_stage_sets",
        lambda _path, **_kwargs: {
            "before": measurement_rows,
            "after_date": measurement_rows.iloc[[1]].copy(),
        },
    )
    selector = H5SessionSelectorTransformer(
        filters=[H5SessionFilter("started_at", op="date>=", value="2026-01-01")],
        session_category="SAMPLE",
    )
    audit = H5MeasurementSetAuditTransformer(
        stage_filters={
            "before": [],
            "after_date": [
                H5SessionFilter("started_at", op="date>=", value="2026-01-01")
            ],
        }
    )
    reader = H5ToDataFrameTransformer(reader=_fake_h5_reader)
    manifest = selector.fit_transform("/tmp/synthetic.h5")
    manifest = audit.fit_transform(manifest)
    out = reader.fit_transform(manifest)

    assert "session_df" in manifest
    assert "h5_stage_frames" in manifest
    assert out["id"].tolist() == ["synthetic.h5"]
    assert _fake_h5_reader.kwargs["h5_session_df"] is manifest["session_df"]


def test_product_column_builder_groups_status_at_specimen_level():
    df = pd.DataFrame(
        {
            "patientId": ["p1", "p1", "p2"],
            "specimen_status": ["BENIGN", "ATYPICAL", "NORMAL"],
            "started_at": ["2026-01-01", "2026-01-01", "2026-01-02"],
            "sample_thickness": [11, 12, 13],
            "calibrant_thickness_mm": [40, 40, 10],
        }
    )

    out = ProductColumnBuilder().fit_transform(df)

    assert out["product_status_group"].tolist() == ["BENIGN", "CANCER", "NORMAL"]
    assert out["product_diagnosis"].tolist()[:2] == ["BENIGN", "CANCER"]
    assert out["patient_product_diagnosis"].tolist()[:2] == ["CANCER", "CANCER"]
    assert out["sample_thickness_mm"].tolist() == [11, 12, 13]


def test_product_status_and_paired_group_filters_are_transformers():
    df = ProductColumnBuilder().fit_transform(
        pd.DataFrame(
            {
                "patientId": ["p1", "p1", "p2", "p2", "p3", "p3"],
                "specimenId": ["l", "r", "l", "r", "l", "r"],
                "specimen_status": [
                    "BENIGN",
                    "CANCER",
                    "BENIGN",
                    "NORMAL",
                    "CANCER",
                    "CANCER",
                ],
            }
        )
    )

    group_filter = ProductStatusGroupFilter(["BENIGN", "CANCER", "NORMAL"])
    grouped = group_filter.fit_transform(df)
    pair_filter = PairedGroupFilter()
    paired = pair_filter.fit_transform(grouped)

    assert grouped["product_status_group"].tolist() == [
        "BENIGN",
        "CANCER",
        "BENIGN",
        "NORMAL",
        "CANCER",
        "CANCER",
    ]
    assert paired["patientId"].tolist() == ["p1", "p1", "p2", "p2"]
    assert set(paired["one_to_one_pair_type"]) == {
        "BENIGN__CANCER",
        "BENIGN__NORMAL",
    }
    assert group_filter.stats_["after_counts"] == group_filter.stats_["counts_pass"]
    assert group_filter.stats_["rows_dropped"] == group_filter.stats_["rows_fail"]
    assert pair_filter.stats_["rows_dropped"] == pair_filter.stats_["rows_fail"]
    assert pair_filter.stats_["after_pair_row_counts"] == {
        "BENIGN__CANCER": 2,
        "BENIGN__NORMAL": 2,
    }


def test_q_range_drop_columns_and_required_columns_transformers():
    df = pd.DataFrame(
        {
            "sample_thickness_mm": [11.0],
            "calibrant_thickness_mm": [40.0],
            "measurement_data": [[1, 2, 3]],
        }
    )
    checked = RequiredColumnsTransformer(
        {
            "sample_thickness_mm": (0.0, None),
            "calibrant_thickness_mm": (2.0, 40.0),
        }
    ).fit_transform(df)
    ranged = ConstantQRangeTransformer(q_min=2.0, q_max=23.0).fit_transform(checked)
    dropper = DropColumnsTransformer(["measurement_data", "missing"])
    out = dropper.fit_transform(ranged)

    assert out["interpolation_q_range"].tolist() == [(2.0, 23.0)]
    assert "measurement_data" not in out.columns
    assert dropper.dropped_columns_ == ["measurement_data"]


def test_keep_columns_transformer_keeps_requested_columns_in_order():
    df = pd.DataFrame({"a": [1], "b": [2], "c": [3]})

    out = KeepColumnsTransformer(["c", "a"]).fit_transform(df)

    assert out.columns.tolist() == ["c", "a"]
    assert out.iloc[0].tolist() == [3, 1]


def test_keep_columns_transformer_raises_for_missing_columns():
    df = pd.DataFrame({"a": [1]})

    with pytest.raises(KeyError, match="Missing kept output columns"):
        KeepColumnsTransformer(["a", "missing"]).fit_transform(df)


def test_keep_columns_transformer_can_ignore_missing_columns():
    df = pd.DataFrame({"a": [1], "b": [2]})

    out = KeepColumnsTransformer(["a", "missing", "b"], errors="ignore").fit_transform(
        df
    )

    assert out.columns.tolist() == ["a", "b"]


def test_keep_columns_transformer_rejects_unknown_errors_mode():
    df = pd.DataFrame({"a": [1]})

    with pytest.raises(ValueError, match="errors must be"):
        KeepColumnsTransformer(["a"], errors="bad").fit_transform(df)


def test_required_columns_transformer_raises_for_invalid_calibrant_thickness():
    df = pd.DataFrame({"calibrant_thickness_mm": [41.0]})

    with pytest.raises(ValueError, match="Invalid values"):
        RequiredColumnsTransformer({"calibrant_thickness_mm": (2.0, 40.0)}).transform(
            df
        )


def test_h5_blob_simple_radial_profile_and_joblib_writer(tmp_path):
    import h5py
    import joblib
    import numpy as np

    h5_path = tmp_path / "simple_blob.h5"
    with h5py.File(h5_path, "w") as h5:
        group = h5.require_group("measurements/m1")
        group.attrs["started_at"] = "2026-05-01 10:00:00"
        group.attrs["patientId"] = "P1"
        group.attrs["specimenId"] = "P1_LEFT"
        group.attrs["specimen_status"] = "BENIGN"
        raw = group.require_group("raw")
        raw.create_dataset("data", data=np.ones((16, 16), dtype=float))

    reader = H5BlobDataFrameTransformer(
        source="npy",
        dataset_candidates=("raw/data",),
    )
    radial = SimpleRadialProfileTransformer(npt=12, q_min=2.0, q_max=23.0)
    writer = JoblibWriterTransformer(tmp_path / "out.joblib")

    df = reader.fit_transform(h5_path)
    df = ColumnValueFilter(
        "started_at",
        op="date in",
        values=["2026-05-01"],
    ).fit_transform(df)
    df = radial.fit_transform(df)
    out = writer.fit_transform(df)
    loaded = joblib.load(tmp_path / "out.joblib")

    assert len(out) == 1
    assert out["measurement_data"].iloc[0].shape == (16, 16)
    assert len(out["q_range"].iloc[0]) == 12
    pd.testing.assert_frame_equal(out, loaded)


def test_joblib_writer_can_store_preprocessing_artifact(tmp_path):
    import joblib

    from xrd_preprocessing import load_preprocessing_dataframe

    df = pd.DataFrame({"a": [1, 2]})
    config = {
        "pipeline": {
            "steps": [
                {
                    "name": "keep",
                    "transformer": "KeepColumnsTransformer",
                    "params": {"columns": ["a"]},
                }
            ]
        }
    }
    writer = JoblibWriterTransformer(
        tmp_path / "artifact.joblib",
        artifact=True,
        preprocessing_config_text=(
            "pipeline:\n"
            "  steps:\n"
            "    - name: keep\n"
            "      transformer: KeepColumnsTransformer\n"
            "      params:\n"
            "        columns: [a]\n"
        ),
        preprocessing_config=config,
        metadata={"input_h5_sha256": "abc"},
    )

    out = writer.fit_transform(df)
    loaded = joblib.load(tmp_path / "artifact.joblib")

    pd.testing.assert_frame_equal(out, df)
    assert loaded["kind"] == "xrd_preprocessing_dataframe"
    assert loaded["version"] == "0.2"
    assert loaded["resolved_pipeline_spec"]["steps"][0]["name"] == "keep"
    assert len(loaded["pipeline_fingerprint"]) == 64
    assert loaded["metadata"]["input_h5_sha256"] == "abc"
    pd.testing.assert_frame_equal(
        load_preprocessing_dataframe(tmp_path / "artifact.joblib"),
        df,
    )
