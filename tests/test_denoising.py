import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone

from xrd_preprocessing import (
    SmoothedPCADenoiser,
    SmoothedPCAProfileTransformer,
    SparsePCADenoiser,
    SparsePCAProfileTransformer,
    second_difference_operator,
    transformer_registry,
)


def _synthetic_profiles(*, seed=7, n_samples=30, n_features=120, noise=0.2):
    rng = np.random.default_rng(seed)
    q = np.linspace(2.0, 12.0, n_features)
    peak_a = np.exp(-0.5 * ((q - 5.0) / 0.22) ** 2)
    peak_b = np.exp(-0.5 * ((q - 8.5) / 0.30) ** 2)
    amplitudes = rng.uniform(0.5, 1.5, size=(n_samples, 2))
    baseline = rng.uniform(0.05, 0.15, size=(n_samples, 1))
    clean = amplitudes[:, [0]] * peak_a + amplitudes[:, [1]] * peak_b + baseline
    noisy = clean + rng.normal(0.0, noise, size=clean.shape)
    return q, clean, noisy


def _profile_df(q, matrix):
    return pd.DataFrame(
        {
            "measurement_id": [f"m{index}" for index in range(len(matrix))],
            "q_range": [q.copy() for _ in matrix],
            "radial_profile_data": [row.copy() for row in matrix],
        }
    )


def test_second_difference_operator_matches_paper_appendix():
    operator = second_difference_operator(5)

    np.testing.assert_array_equal(
        operator,
        np.asarray(
            [
                [1.0, -2.0, 1.0, 0.0, 0.0],
                [0.0, 1.0, -2.0, 1.0, 0.0],
                [0.0, 0.0, 1.0, -2.0, 1.0],
            ]
        ),
    )


def test_smoothed_pca_denoises_and_builds_projection_filter():
    _, clean, noisy = _synthetic_profiles(noise=0.25)
    denoiser = SmoothedPCADenoiser(n_components=3, smoothing=20.0)

    filtered = denoiser.fit_transform(noisy)

    noisy_rmse = np.sqrt(np.mean((noisy - clean) ** 2))
    filtered_rmse = np.sqrt(np.mean((filtered - clean) ** 2))
    assert filtered_rmse < noisy_rmse
    np.testing.assert_allclose(
        np.dot(denoiser.filter_matrix_, denoiser.filter_matrix_),
        denoiser.filter_matrix_,
        atol=1e-10,
    )
    assert denoiser.components_.shape == (3, noisy.shape[1])
    assert np.all(np.diff(denoiser.eigenvalues_) <= 0.0)


def test_smoothed_pca_zero_penalty_matches_uncentered_pca_projection():
    _, _, noisy = _synthetic_profiles()
    denoiser = SmoothedPCADenoiser(n_components=3, smoothing=0.0).fit(noisy)
    _, _, right_vectors = np.linalg.svd(noisy, full_matrices=False)
    expected_filter = np.dot(right_vectors[:3].T, right_vectors[:3])

    np.testing.assert_allclose(denoiser.filter_matrix_, expected_filter, atol=1e-9)


def test_sparse_pca_reconstructs_profiles_with_sparse_components():
    _, clean, noisy = _synthetic_profiles(noise=0.12)
    denoiser = SparsePCADenoiser(
        n_components=2,
        alpha=0.5,
        max_iter=500,
        random_state=11,
    )

    reconstructed = denoiser.fit_transform(noisy)
    scores = denoiser.latent_transform(noisy)

    assert reconstructed.shape == noisy.shape
    assert scores.shape == (noisy.shape[0], 2)
    assert np.isfinite(reconstructed).all()
    assert np.any(denoiser.components_ == 0.0)
    assert np.all(denoiser.component_nonzero_counts_ < noisy.shape[1])
    assert np.sqrt(np.mean((reconstructed - clean) ** 2)) < np.sqrt(
        np.mean((noisy - clean) ** 2)
    )


def test_profile_transformers_preserve_source_and_write_distinct_outputs():
    q, _, noisy = _synthetic_profiles(n_samples=12, n_features=60)
    train_df = _profile_df(q, noisy[:8])
    test_df = _profile_df(q, noisy[8:])
    smoothed = SmoothedPCAProfileTransformer(
        n_components=3,
        smoothing=20.0,
    ).fit(train_df)
    sparse = SparsePCAProfileTransformer(
        n_components=2,
        alpha=0.2,
        max_iter=300,
        random_state=3,
    ).fit(train_df)

    smoothed_out = smoothed.transform(test_df)
    sparse_out = sparse.transform(test_df)

    assert smoothed_out["measurement_id"].tolist() == test_df["measurement_id"].tolist()
    assert "radial_profile_data_smoothed_pca" in smoothed_out
    assert "radial_profile_data_sparse_pca" in sparse_out
    np.testing.assert_array_equal(
        smoothed_out["radial_profile_data"].iloc[0],
        test_df["radial_profile_data"].iloc[0],
    )
    assert smoothed.n_samples_fit_ == 8
    assert smoothed.stats_["transform_rows"] == 4
    assert sparse.stats_["transform_rows"] == 4


def test_profile_transformers_reject_misaligned_or_changed_q_grids():
    q, _, noisy = _synthetic_profiles(n_samples=8, n_features=40)
    train_df = _profile_df(q, noisy)
    train_df.at[1, "q_range"] = q + 0.01

    with pytest.raises(ValueError, match="same aligned q grid"):
        SmoothedPCAProfileTransformer(n_components=2).fit(train_df)

    fitted = SparsePCAProfileTransformer(
        n_components=2,
        alpha=0.2,
        max_iter=200,
    ).fit(_profile_df(q, noisy))
    changed_df = _profile_df(q + 0.01, noisy)
    with pytest.raises(ValueError, match="differs from fitted q grid"):
        fitted.transform(changed_df)


def test_smoothed_profile_transformer_requires_uniform_increasing_q_grid():
    q, _, noisy = _synthetic_profiles(n_samples=8, n_features=40)
    nonuniform_q = q.copy()
    nonuniform_q[20:] += 0.01

    with pytest.raises(ValueError, match="uniformly spaced q grid"):
        SmoothedPCAProfileTransformer(n_components=2).fit(
            _profile_df(nonuniform_q, noisy)
        )

    with pytest.raises(ValueError, match="strictly increasing q grid"):
        SmoothedPCAProfileTransformer(n_components=2).fit(
            _profile_df(q[::-1], noisy[:, ::-1])
        )


def test_smoothed_profile_transformer_accepts_uniform_float32_q_grid():
    q, _, noisy = _synthetic_profiles(n_samples=8, n_features=200)

    fitted = SmoothedPCAProfileTransformer(n_components=2).fit(
        _profile_df(q.astype(np.float32), noisy)
    )

    assert fitted.n_features_in_ == 200


@pytest.mark.parametrize(
    "transformer",
    [
        SmoothedPCAProfileTransformer(
            n_components=2,
            output_column="radial_profile_data",
        ),
        SparsePCAProfileTransformer(
            n_components=2,
            output_column="radial_profile_data",
        ),
    ],
)
def test_profile_transformers_refuse_to_overwrite_source_profiles(transformer):
    q, _, noisy = _synthetic_profiles(n_samples=8, n_features=30)

    with pytest.raises(ValueError, match="preserve the source profile column"):
        transformer.fit(_profile_df(q, noisy))


@pytest.mark.parametrize(
    ("denoiser", "message"),
    [
        (SmoothedPCADenoiser(n_components=0), "n_components"),
        (SmoothedPCADenoiser(smoothing=-1.0), "smoothing"),
        (SparsePCADenoiser(alpha=-1.0), "alpha"),
        (SparsePCADenoiser(method="bad"), "method"),
    ],
)
def test_denoisers_reject_invalid_configuration(denoiser, message):
    _, _, noisy = _synthetic_profiles(n_samples=5, n_features=20)

    with pytest.raises((TypeError, ValueError), match=message):
        denoiser.fit(noisy)


def test_denoising_transformers_are_available_to_yaml_pipeline_registry():
    registry = transformer_registry()

    assert registry["SmoothedPCAProfileTransformer"] is SmoothedPCAProfileTransformer
    assert registry["SparsePCAProfileTransformer"] is SparsePCAProfileTransformer


def test_denoisers_are_cloneable_and_joblib_serializable(tmp_path):
    import joblib

    _, _, noisy = _synthetic_profiles(n_samples=8, n_features=30)
    denoisers = [
        SmoothedPCADenoiser(n_components=2, smoothing=10.0),
        SparsePCADenoiser(n_components=2, alpha=0.2, max_iter=200),
    ]
    for index, original in enumerate(denoisers):
        cloned = clone(original)
        fitted = cloned.fit(noisy)
        path = tmp_path / f"pca_denoiser_{index}.joblib"
        joblib.dump(fitted, path)
        restored = joblib.load(path)

        assert cloned.get_params() == original.get_params()
        np.testing.assert_allclose(restored.transform(noisy), fitted.transform(noisy))
