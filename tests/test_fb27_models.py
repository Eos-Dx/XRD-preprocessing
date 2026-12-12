"""Regression tests for the two research handoff routes; synthetic scans only."""

from dataclasses import replace
from types import SimpleNamespace

import h5py
import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.preprocessing import StandardScaler

from xrd_preprocessing import (
    PolarMap,
    PolarTransformer,
    PolarFBTransformer,
    extract_fb27_features,
    fit_polar_fb,
)
from xrd_preprocessing import fb27_h5, fb27_models
from xrd_preprocessing.fb27_h5 import fb27_pipeline
from xrd_preprocessing.fb27_models import FB27Recipe, FrozenFB27


@pytest.fixture(scope="module")
def exam():
    rng = np.random.default_rng(42)
    q = 2 + (np.arange(100) + 0.5) * 0.21
    phi = np.arange(-178.0, 180, 4)
    w = rng.uniform(0.2, 1, (90, 100))
    w[:35] = 0
    imgs = []
    for i in range(5):
        peak = np.exp(-(((q - 14 - 0.07 * i) / 2.5) ** 2))
        y = 2 + (3 + 0.3 * i) * peak + 0.1 * np.sin(q + i)
        y = y + (0.03 + 0.003 * i) * np.cos(np.deg2rad(2 * phi[:, None]) + i)
        imgs.append(np.where(w > 0, y, np.nan))
    cloud = rng.normal(0, 0.17, (35, 27))
    cloud[:, 0] += 1
    roles = np.array([True, False, True, False, False])
    maps = [PolarMap(q, phi, img, w) for img in imgs]
    stage = fb27_pipeline()[1]
    result = stage.fit_transform(pd.DataFrame({"polar_map": maps}))
    return list(result.polar_fb_frame), roles, cloud, maps


def test_archived_projection(exam):
    frames, roles, cloud, maps = exam
    projection, fb = clone(fb27_pipeline()).steps
    assert isinstance(projection[1], PolarTransformer)
    assert isinstance(fb[1], PolarFBTransformer)
    assert fb[1].handoff_arithmetic and fb[1].n_coefficients == 27
    frame = frames[0]
    assert frame.coefficient_order == tuple(
        (m, phase, k)
        for m, phase in [(0, "constant"), (2, "cos"), (2, "sin")]
        for k in range(9)
    )
    # Golden values from the original independent basis27 / fit_map implementation.
    np.testing.assert_allclose(
        frame.coefficients[[0, 1, 7, 9, 10, 17, 18, 19, 26]],
        [
            0.7843115142801517,
            0.894138079836083,
            0.88287287609695,
            0.03759650601869459,
            -0.001383312154560498,
            -0.03181965494598261,
            -0.0024879097445264257,
            0.0009949115828909777,
            0.03404183205272692,
        ],
        atol=1e-10,
        rtol=0,
    )
    band = (frame.q >= 6.7) & (frame.q <= 7.1)
    assert np.median(frame.project_profile()[band]) == pytest.approx(1.0)
    assert np.isnan(frame.reconstruct()[:35]).all()
    generic = fit_polar_fb(maps[0], n_coefficients=27)
    assert generic.handoff_profile is None
    np.testing.assert_allclose(generic.coefficients, frame.coefficients, atol=1e-10)
    with pytest.raises(ValueError, match="Handoff requires"):
        fit_polar_fb(maps[0], n_coefficients=24, handoff_arithmetic=True)


@pytest.mark.parametrize(
    ("route", "expected"),
    [
        (
            "SD7DB",
            [
                4.827704073211237,
                0.3519153462582787,
                0.12355113590062063,
                0.1344886884520745,
                0.08869159173705148,
                2.315048143284273,
                2.0031365552981346,
            ],
        ),
        (
            "W5N",
            [
                2.99359028319899,
                0.8993450990590468,
                0.16774668953649433,
                3.1349274844500643,
                3.185706236016981,
            ],
        ),
    ],
)
def test_original_feature_vectors_and_order(exam, route, expected):
    frames, roles, cloud, _ = exam
    recipe = FB27Recipe(route)
    row = extract_fb27_features(frames, roles, cloud, route=route)
    assert tuple(row) == recipe.columns
    # Golden outputs from aramina.fb27_h5 on the same unequal-size synthetic exam.
    data = pd.DataFrame([row], index=["synthetic"]).iloc[:, ::-1].assign(label=1)
    np.testing.assert_allclose(recipe.matrix(data)[0], expected, atol=1e-9, rtol=1e-10)
    reordered = extract_fb27_features(frames[::-1], roles[::-1], cloud, route=route)
    np.testing.assert_allclose(list(reordered.values()), expected, atol=1e-9)
    swapped = extract_fb27_features(frames, ~roles, cloud, route=route)
    assert list(swapped.values())[0] == pytest.approx(expected[0])
    assert list(swapped.values())[1] != pytest.approx(expected[1])
    if route == "W5N":
        assert swapped["fb27_contra_w1_to_normal"] == pytest.approx(expected[3])
    else:
        assert swapped["biopsied_normal_center"] != pytest.approx(expected[5])


@pytest.mark.parametrize(
    "change",
    [
        {"normalization": "j0"},
        {"radial_basis": "dini"},
        {"q_bounds": (1.5, 23)},
        {"coefficients": np.ones(24)},
        {"coefficients": np.full(27, np.nan)},
    ],
)
def test_reject_incompatible_basis(exam, change):
    frames, roles, cloud, _ = exam
    with pytest.raises(ValueError, match="Dirichlet"):
        extract_fb27_features(
            [replace(frames[0], **change), *frames[1:]], roles, cloud, route="W5N"
        )


def test_exam_contract(exam):
    frames, roles, cloud, _ = exam
    for invalid in [roles.astype(int), roles[:-1], np.ones(5, dtype=bool)]:
        with pytest.raises(ValueError, match="roles"):
            extract_fb27_features(frames, invalid, cloud, route="W5N")
    with pytest.raises(ValueError, match="NORMAL"):
        extract_fb27_features(frames, roles, cloud[:, :9], route="SD7DB")
    with pytest.raises(ValueError, match="center"):
        extract_fb27_features(
            frames, roles, cloud, route="W5N", normal_center=np.zeros(27)
        )


def test_unfitted_recipe_and_cutoff():
    with pytest.raises(ValueError, match="SD7DB or W5N"):
        FB27Recipe("SD7DC")
    recipe = FB27Recipe("W5N")
    pipeline = recipe.new_estimator()
    assert isinstance(pipeline[0], StandardScaler)
    assert not hasattr(pipeline[0], "mean_") and not hasattr(pipeline[1], "coef_")
    assert pipeline[1].C == 0.3 and pipeline[1].max_iter == 5000
    assert pipeline[1].class_weight == "balanced"
    y = pd.Series([1] * 20 + [0] * 3)
    p = pd.Series([0.9] * 19 + [0.1, 0.8, 0.5, 0.2])
    assert recipe.training_cutoff(y, p) == 0.9
    for bad in [y[::-1], y * 0, y + 1]:
        with pytest.raises(ValueError, match="both binary"):
            recipe.training_cutoff(bad, p)
    x = pd.DataFrame(np.ones((2, 5)), columns=recipe.columns)
    for bad in [
        x.iloc[:, :4],
        x.set_axis(["same", "same"]),
        x * np.nan,
        x.assign(patientId=["a", "a"]),
    ]:
        with pytest.raises(ValueError):
            recipe.matrix(bad)


def test_checksums_before_deserialization(tmp_path, monkeypatch):
    (tmp_path / "normal_fb27.npy").write_bytes(b"not a reference")
    with pytest.raises(ValueError, match="checksum mismatch"):
        FrozenFB27(tmp_path, route="SD7DB")
    np.save(tmp_path / "normal_fb27.npy", np.ones((96, 27)))
    monkeypatch.setattr(
        fb27_models,
        "_NORMAL_SHA",
        fb27_models.sha256((tmp_path / "normal_fb27.npy").read_bytes()).hexdigest(),
    )
    (tmp_path / "SD7DB").mkdir()
    (tmp_path / "SD7DB" / "model.joblib").write_bytes(b"not a model")
    monkeypatch.setattr(
        fb27_models.joblib, "load", lambda _: pytest.fail("unverified object")
    )
    with pytest.raises(ValueError, match="checksum mismatch: model.joblib"):
        FrozenFB27(tmp_path, route="SD7DB")


@pytest.mark.parametrize("route", ["SD7DB", "W5N"])
def test_frozen_operating_point_is_inclusive_without_rounding(route):
    model = object.__new__(FrozenFB27)
    model.recipe = FB27Recipe(route)
    cutoff = model.threshold
    p = np.array([np.nextafter(cutoff, 0), cutoff, np.nextafter(cutoff, 1)])
    model._estimator = SimpleNamespace(
        predict_proba=lambda x: np.column_stack([1 - p, p])
    )
    rows = pd.DataFrame(
        1.0, index=["below", "tied", "above"], columns=model.recipe.columns
    )
    got = model.predict_features(rows)
    assert got.decision.tolist() == [False, True, True]
    np.testing.assert_array_equal(got.positive_score, p)
    with pytest.raises(AttributeError):
        model.threshold = 0.5


def test_reviewed_h5_selection(tmp_path, monkeypatch):
    path = tmp_path / "synthetic.h5"
    with h5py.File(path, "w") as f:
        f.attrs.update(schema_version="0.3", format="xrd-session-archive")
        cal = f.create_group("sessions/cal/session")
        cal.attrs.update(session_uid="cal", category="CALIBRATION")
        ag = cal.create_group("sets/ag")
        ag.attrs["measurement_type_name"] = "Silver Behenate"
        ag["acquisition/sample_thickness"] = 1.5
        ag["acquisition/sample_thickness"].attrs["units"] = "mm"
        for side in ["LEFT", "RIGHT"]:
            s = f.create_group(f"sessions/{side}/session")
            s.attrs.update(session_uid=side, category="SAMPLE")
            s["dependencies"] = '[{"role":"calibration","session_uid":"cal"}]'
            for i in range(2):
                g = s.create_group(f"sets/{i}")
                g.attrs.update(
                    set_uid=f"{side}{i}", measurement_type_name="Sample Main"
                )

    def meta(*, session, **kwargs):
        side = session.attrs["session_uid"]
        return {"patientId": "test", "side": side, "biopsy": side == "LEFT"}

    monkeypatch.setattr(fb27_h5, "_session_metadata_row", meta)
    ids = ["RIGHT0", "LEFT1", "LEFT0", "RIGHT1"]
    sessions, roles = fb27_h5._reviewed_sessions(path, "test", "L", ids)
    np.testing.assert_array_equal(roles, [False, True, True, False])
    assert sessions.calibrant_thickness_mm.tolist() == [1.5, 1.5]
    for patient, side, scans in [
        ("test", "L", ids + ids),
        ("test", "R", ids),
        ("other", "L", ids),
        ("test", "L", ids[:-1] + ["absent"]),
    ]:
        with pytest.raises(ValueError):
            fb27_h5._reviewed_sessions(path, patient, side, scans)


def test_handoff_mask_isolated_pixels_only(monkeypatch):
    img = np.ones((8, 8))
    img[2, 2] = img[5, 5] = img[5, 6] = 1000
    img[0, 0] = np.nan
    row = SimpleNamespace(
        measurement_data=img,
        gfrm_conversion_metadata={
            "gain_adu_per_photon": 1,
            "baseline_adu": 0,
            "full_scale": 1000,
        },
        sample_thickness_mm=40,
        calibrant_thickness_mm=1,
        ponifile="fixture",
    )
    ai = SimpleNamespace(array_from_unit=lambda shape, unit: np.full(shape, 10.0))
    monkeypatch.setattr(fb27_h5, "_copy_integrator_from_poni_text", lambda _: ai)
    monkeypatch.setattr(fb27_h5, "_adjust_integrator_distance", lambda *_: None)
    assert np.argwhere(fb27_h5._reviewed_mask(row)).tolist() == [[0, 0], [2, 2]]
    row.sample_thickness_mm = np.nan
    with pytest.raises(ValueError, match="thickness"):
        fb27_h5._reviewed_mask(row)
    row.gfrm_conversion_metadata = {}
    with pytest.raises(ValueError, match="Missing full-scale"):
        fb27_h5._reviewed_mask(row)
