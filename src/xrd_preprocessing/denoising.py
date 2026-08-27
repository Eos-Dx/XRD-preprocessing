"""Principal-component denoisers for aligned XRD profiles.

``SmoothedPCADenoiser`` implements the roughness-penalized generalized
eigenproblem described by Chen et al. (Anal. Chem. 2005, 77, 6563-6570).
``SparsePCADenoiser`` reconstructs profiles from scikit-learn SparsePCA
components. Fit either method on training profiles only to avoid leakage.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.linalg import eigh
from sklearn.decomposition import SparsePCA as _SklearnSparsePCA
from sklearn.utils.validation import check_is_fitted

from ._compat import BaseEstimator, TransformerMixin


def second_difference_operator(n_features: int) -> np.ndarray:
    """Return the ``(n_features - 2) x n_features`` roughness operator."""
    if isinstance(n_features, bool) or not isinstance(n_features, (int, np.integer)):
        raise TypeError("n_features must be an integer.")
    if int(n_features) < 3:
        raise ValueError("Smoothed PCA requires at least three profile points.")
    return np.diff(np.eye(int(n_features), dtype=float), n=2, axis=0)


def _profile_matrix(X: Any) -> np.ndarray:
    matrix = np.asarray(X, dtype=float)
    if matrix.ndim != 2:
        raise ValueError("X must be a 2D profile matrix.")
    if matrix.shape[0] == 0 or matrix.shape[1] == 0:
        raise ValueError("X must contain at least one profile and one feature.")
    if not bool(np.isfinite(matrix).all()):
        raise ValueError("X must contain only finite profile values.")
    return matrix


def _validated_n_components(
    n_components: int,
    *,
    n_samples: int,
    n_features: int,
) -> int:
    if isinstance(n_components, bool) or not isinstance(
        n_components, (int, np.integer)
    ):
        raise TypeError("n_components must be an integer.")
    value = int(n_components)
    maximum = min(n_samples, n_features)
    if value < 1 or value > maximum:
        raise ValueError(f"n_components must be between 1 and {maximum}.")
    return value


def _validated_nonnegative_float(value: float, *, name: str) -> float:
    result = float(value)
    if not np.isfinite(result) or result < 0.0:
        raise ValueError(f"{name} must be finite and nonnegative.")
    return result


class SmoothedPCADenoiser(TransformerMixin, BaseEstimator):
    """Denoise profiles with roughness-penalized smoothed PCA.

    The estimator solves ``X.T X r = lambda (I + k Q.T Q) r`` and projects
    profiles onto the space spanned by the leading generalized eigenvectors.
    ``center=False`` follows the attached XRD paper.
    """

    def __init__(
        self,
        *,
        n_components: int = 3,
        smoothing: float = 20.0,
        center: bool = False,
    ) -> None:
        self.n_components = n_components
        self.smoothing = smoothing
        self.center = center

    def fit(self, X: Any, y: Any = None):
        _ = y
        matrix = _profile_matrix(X)
        n_samples, n_features = matrix.shape
        n_components = _validated_n_components(
            self.n_components,
            n_samples=n_samples,
            n_features=n_features,
        )
        smoothing = _validated_nonnegative_float(
            self.smoothing,
            name="smoothing",
        )
        if type(self.center) is not bool:
            raise TypeError("center must be a boolean.")

        mean = matrix.mean(axis=0) if self.center else np.zeros(n_features)
        centered = matrix - mean
        roughness_operator = second_difference_operator(n_features)
        roughness_matrix = np.dot(roughness_operator.T, roughness_operator)
        metric = np.eye(n_features) + smoothing * roughness_matrix
        gram = np.dot(centered.T, centered)
        eigenvalues, eigenvectors = eigh(
            gram,
            metric,
            subset_by_index=[n_features - n_components, n_features - 1],
            check_finite=False,
        )
        order = np.argsort(eigenvalues)[::-1]
        basis = eigenvectors[:, order]
        projection = np.dot(basis, np.linalg.pinv(basis))
        if not bool(np.isfinite(projection).all()):
            raise FloatingPointError("Smoothed PCA produced a non-finite filter.")

        self.mean_ = mean
        self.components_ = basis.T
        self.eigenvalues_ = eigenvalues[order]
        self.filter_matrix_ = projection
        self.roughness_operator_ = roughness_operator
        self.component_roughness_ = np.einsum(
            "ij,jk,ik->i",
            self.components_,
            roughness_matrix,
            self.components_,
        )
        self.n_components_ = n_components
        self.n_features_in_ = n_features
        self.n_samples_fit_ = n_samples
        return self

    def transform(self, X: Any) -> np.ndarray:
        check_is_fitted(self, attributes=["filter_matrix_", "mean_"])
        matrix = _profile_matrix(X)
        if matrix.shape[1] != self.n_features_in_:
            raise ValueError(
                f"X has {matrix.shape[1]} features; expected {self.n_features_in_}."
            )
        transformed = np.dot(matrix - self.mean_, self.filter_matrix_) + self.mean_
        if not bool(np.isfinite(transformed).all()):
            raise FloatingPointError("Smoothed PCA produced non-finite profiles.")
        return transformed


class SparsePCADenoiser(TransformerMixin, BaseEstimator):
    """Denoise profiles by reconstruction from sparse PCA components."""

    def __init__(
        self,
        *,
        n_components: int = 3,
        alpha: float = 1.0,
        ridge_alpha: float = 0.01,
        max_iter: int = 1000,
        tol: float = 1e-8,
        method: str = "lars",
        n_jobs: int | None = None,
        random_state: int | None = 0,
    ) -> None:
        self.n_components = n_components
        self.alpha = alpha
        self.ridge_alpha = ridge_alpha
        self.max_iter = max_iter
        self.tol = tol
        self.method = method
        self.n_jobs = n_jobs
        self.random_state = random_state

    def fit(self, X: Any, y: Any = None):
        _ = y
        matrix = _profile_matrix(X)
        n_samples, n_features = matrix.shape
        n_components = _validated_n_components(
            self.n_components,
            n_samples=n_samples,
            n_features=n_features,
        )
        alpha = _validated_nonnegative_float(self.alpha, name="alpha")
        ridge_alpha = _validated_nonnegative_float(
            self.ridge_alpha,
            name="ridge_alpha",
        )
        tol = _validated_nonnegative_float(self.tol, name="tol")
        if isinstance(self.max_iter, bool) or not isinstance(
            self.max_iter, (int, np.integer)
        ):
            raise TypeError("max_iter must be an integer.")
        if int(self.max_iter) < 1:
            raise ValueError("max_iter must be at least 1.")
        if self.method not in {"lars", "cd"}:
            raise ValueError("method must be 'lars' or 'cd'.")

        model = _SklearnSparsePCA(
            n_components=n_components,
            alpha=alpha,
            ridge_alpha=ridge_alpha,
            max_iter=int(self.max_iter),
            tol=tol,
            method=self.method,
            n_jobs=self.n_jobs,
            random_state=self.random_state,
        )
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            model.fit(matrix)
        if not bool(np.isfinite(model.components_).all()) or not bool(
            np.isfinite(model.mean_).all()
        ):
            raise FloatingPointError("Sparse PCA produced non-finite fitted values.")
        self.model_ = model
        self.components_ = model.components_
        self.mean_ = model.mean_
        self.n_components_ = n_components
        self.n_features_in_ = n_features
        self.n_samples_fit_ = n_samples
        self.n_iter_ = model.n_iter_
        self.component_nonzero_counts_ = np.count_nonzero(
            self.components_,
            axis=1,
        )
        return self

    def transform(self, X: Any) -> np.ndarray:
        check_is_fitted(self, attributes=["model_", "components_"])
        matrix = _profile_matrix(X)
        if matrix.shape[1] != self.n_features_in_:
            raise ValueError(
                f"X has {matrix.shape[1]} features; expected {self.n_features_in_}."
            )
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            scores = self.model_.transform(matrix)
            transformed = self.model_.inverse_transform(scores)
        if not bool(np.isfinite(transformed).all()):
            raise FloatingPointError("Sparse PCA produced non-finite profiles.")
        return transformed

    def latent_transform(self, X: Any) -> np.ndarray:
        """Return sparse-component scores instead of reconstructed profiles."""
        check_is_fitted(self, attributes=["model_", "components_"])
        matrix = _profile_matrix(X)
        if matrix.shape[1] != self.n_features_in_:
            raise ValueError(
                f"X has {matrix.shape[1]} features; expected {self.n_features_in_}."
            )
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            scores = self.model_.transform(matrix)
        if not bool(np.isfinite(scores).all()):
            raise FloatingPointError("Sparse PCA produced non-finite scores.")
        return scores


def _dataframe_profile_matrix(
    X: pd.DataFrame,
    *,
    profile_column: str,
    q_column: str,
) -> tuple[np.ndarray, np.ndarray]:
    if not isinstance(X, pd.DataFrame):
        raise TypeError("X must be a pandas DataFrame.")
    missing = [column for column in (q_column, profile_column) if column not in X]
    if missing:
        raise KeyError(f"Missing profile columns: {missing}")
    if X.empty:
        raise ValueError("X must contain at least one profile row.")

    profiles = []
    q_values = []
    for q, profile in zip(X[q_column], X[profile_column], strict=True):
        q_array = np.asarray(q, dtype=float)
        profile_array = np.asarray(profile, dtype=float)
        if q_array.ndim != 1 or profile_array.ndim != 1:
            raise ValueError("q and profile values must be 1D arrays.")
        if q_array.size != profile_array.size:
            raise ValueError("q and profile arrays must have equal lengths.")
        if not bool(np.isfinite(q_array).all()):
            raise ValueError("q arrays must contain only finite values.")
        profiles.append(profile_array)
        q_values.append(q_array)

    matrix = _profile_matrix(profiles)
    q_grid = q_values[0]
    for q_array in q_values[1:]:
        if q_array.shape != q_grid.shape or not np.allclose(
            q_array,
            q_grid,
            rtol=1e-9,
            atol=1e-12,
        ):
            raise ValueError("All profiles must use the same aligned q grid.")
    return matrix, q_grid.copy()


def _validate_uniform_q_grid(q_grid: np.ndarray) -> None:
    if q_grid.size < 3:
        raise ValueError("Smoothed PCA requires at least three q points.")
    spacing = np.diff(q_grid)
    if not bool((spacing > 0.0).all()):
        raise ValueError("Smoothed PCA requires a strictly increasing q grid.")
    if not np.allclose(spacing, spacing[0], rtol=5e-4, atol=1e-12):
        raise ValueError("Smoothed PCA requires a uniformly spaced q grid.")


def _validate_output_column(
    X: pd.DataFrame,
    *,
    profile_column: str,
    output_column: str,
) -> None:
    if not isinstance(X, pd.DataFrame):
        raise TypeError("X must be a pandas DataFrame.")
    if not output_column:
        raise ValueError("output_column must be nonempty.")
    if output_column == profile_column:
        raise ValueError("output_column must preserve the source profile column.")
    if output_column in X.columns:
        raise ValueError(f"Output column already exists: {output_column}")


class SmoothedPCAProfileTransformer(TransformerMixin, BaseEstimator):
    """Add smoothed-PCA reconstructions to an aligned-profile DataFrame."""

    def __init__(
        self,
        *,
        n_components: int = 3,
        smoothing: float = 20.0,
        center: bool = False,
        q_column: str = "q_range",
        profile_column: str = "radial_profile_data",
        output_column: str = "radial_profile_data_smoothed_pca",
    ) -> None:
        self.n_components = n_components
        self.smoothing = smoothing
        self.center = center
        self.q_column = q_column
        self.profile_column = profile_column
        self.output_column = output_column

    def fit(self, X: pd.DataFrame, y: Any = None):
        _validate_output_column(
            X,
            profile_column=self.profile_column,
            output_column=self.output_column,
        )
        matrix, q_grid = _dataframe_profile_matrix(
            X,
            profile_column=self.profile_column,
            q_column=self.q_column,
        )
        _validate_uniform_q_grid(q_grid)
        denoiser = SmoothedPCADenoiser(
            n_components=self.n_components,
            smoothing=self.smoothing,
            center=self.center,
        ).fit(matrix, y)
        self.denoiser_ = denoiser
        self.q_grid_ = q_grid
        self.n_features_in_ = matrix.shape[1]
        self.n_samples_fit_ = matrix.shape[0]
        self.stats_ = {
            "filter_type": "smoothed_pca",
            "fit_rows": int(matrix.shape[0]),
            "n_features": int(matrix.shape[1]),
            "n_components": int(denoiser.n_components_),
            "smoothing": float(self.smoothing),
            "center": bool(self.center),
            "profile_column": self.profile_column,
            "output_column": self.output_column,
        }
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        check_is_fitted(self, attributes=["denoiser_", "q_grid_"])
        _validate_output_column(
            X,
            profile_column=self.profile_column,
            output_column=self.output_column,
        )
        matrix, q_grid = _dataframe_profile_matrix(
            X,
            profile_column=self.profile_column,
            q_column=self.q_column,
        )
        _validate_uniform_q_grid(q_grid)
        if q_grid.shape != self.q_grid_.shape or not np.allclose(
            q_grid,
            self.q_grid_,
            rtol=1e-9,
            atol=1e-12,
        ):
            raise ValueError("Transform q grid differs from fitted q grid.")
        denoised = self.denoiser_.transform(matrix)
        out = X.copy()
        out[self.output_column] = [row.copy() for row in denoised]
        self.stats_ = {**self.stats_, "transform_rows": int(len(out))}
        return out


class SparsePCAProfileTransformer(TransformerMixin, BaseEstimator):
    """Add sparse-PCA reconstructions to an aligned-profile DataFrame."""

    def __init__(
        self,
        *,
        n_components: int = 3,
        alpha: float = 1.0,
        ridge_alpha: float = 0.01,
        max_iter: int = 1000,
        tol: float = 1e-8,
        method: str = "lars",
        n_jobs: int | None = None,
        random_state: int | None = 0,
        q_column: str = "q_range",
        profile_column: str = "radial_profile_data",
        output_column: str = "radial_profile_data_sparse_pca",
    ) -> None:
        self.n_components = n_components
        self.alpha = alpha
        self.ridge_alpha = ridge_alpha
        self.max_iter = max_iter
        self.tol = tol
        self.method = method
        self.n_jobs = n_jobs
        self.random_state = random_state
        self.q_column = q_column
        self.profile_column = profile_column
        self.output_column = output_column

    def fit(self, X: pd.DataFrame, y: Any = None):
        _validate_output_column(
            X,
            profile_column=self.profile_column,
            output_column=self.output_column,
        )
        matrix, q_grid = _dataframe_profile_matrix(
            X,
            profile_column=self.profile_column,
            q_column=self.q_column,
        )
        denoiser = SparsePCADenoiser(
            n_components=self.n_components,
            alpha=self.alpha,
            ridge_alpha=self.ridge_alpha,
            max_iter=self.max_iter,
            tol=self.tol,
            method=self.method,
            n_jobs=self.n_jobs,
            random_state=self.random_state,
        ).fit(matrix, y)
        self.denoiser_ = denoiser
        self.q_grid_ = q_grid
        self.n_features_in_ = matrix.shape[1]
        self.n_samples_fit_ = matrix.shape[0]
        self.stats_ = {
            "filter_type": "sparse_pca",
            "fit_rows": int(matrix.shape[0]),
            "n_features": int(matrix.shape[1]),
            "n_components": int(denoiser.n_components_),
            "alpha": float(self.alpha),
            "ridge_alpha": float(self.ridge_alpha),
            "profile_column": self.profile_column,
            "output_column": self.output_column,
        }
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        check_is_fitted(self, attributes=["denoiser_", "q_grid_"])
        _validate_output_column(
            X,
            profile_column=self.profile_column,
            output_column=self.output_column,
        )
        matrix, q_grid = _dataframe_profile_matrix(
            X,
            profile_column=self.profile_column,
            q_column=self.q_column,
        )
        if q_grid.shape != self.q_grid_.shape or not np.allclose(
            q_grid,
            self.q_grid_,
            rtol=1e-9,
            atol=1e-12,
        ):
            raise ValueError("Transform q grid differs from fitted q grid.")
        denoised = self.denoiser_.transform(matrix)
        out = X.copy()
        out[self.output_column] = [row.copy() for row in denoised]
        self.stats_ = {**self.stats_, "transform_rows": int(len(out))}
        return out


__all__ = [
    "SmoothedPCADenoiser",
    "SmoothedPCAProfileTransformer",
    "SparsePCADenoiser",
    "SparsePCAProfileTransformer",
    "second_difference_operator",
]
