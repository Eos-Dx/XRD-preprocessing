# Experimental Principal-Component Denoising

Status: research prototype. Not enabled in canonical product preprocessing.

## Methods

### Smoothed PCA

`SmoothedPCADenoiser` implements Chen et al., *Analytical Chemistry* 2005,
77, 6563-6570, DOI `10.1021/ac050616c`:

```text
X.T X r_i = lambda_i (I + k Q.T Q) r_i
F = R R+
X_filtered = X F
```

`Q` is the second-difference operator. `k` is exposed as `smoothing`.
`center=False` matches the paper. The DataFrame transformer requires identical,
strictly increasing, uniformly spaced q grids.

### Sparse PCA

`SparsePCADenoiser` wraps scikit-learn `SparsePCA`, then reconstructs profiles
from sparse components. `alpha` controls L1 sparsity. Sparse PCA is a separate
feature-selection/reconstruction comparator; it is not the paper's SPCA.

## DataFrame API

```python
from xrd_preprocessing import (
    SmoothedPCAProfileTransformer,
    SparsePCAProfileTransformer,
)

smoothed = SmoothedPCAProfileTransformer(
    n_components=3,
    smoothing=20.0,
).fit(train_df)
train_smoothed = smoothed.transform(train_df)
test_smoothed = smoothed.transform(test_df)

sparse = SparsePCAProfileTransformer(
    n_components=3,
    alpha=1.0,
).fit(train_df)
train_sparse = sparse.transform(train_df)
test_sparse = sparse.transform(test_df)
```

Default output columns:

```text
radial_profile_data_smoothed_pca
radial_profile_data_sparse_pca
```

Input `radial_profile_data` is preserved.

## Leakage Control

Split by patient and specimen before fitting either denoiser. For cross-validation,
fit a new denoiser inside each training fold. Never fit components on the complete
dataset before model evaluation. Record training manifest, parameter grid, fitted
object, and output feature schema in the same MLflow run as the downstream model.

## Required Validation

Evaluate each method against unchanged canonical preprocessing:

```text
peak position error
peak width and integrated-area error
weak-peak retention
false-peak/artifact rate
negative reconstructed intensity rate
replicate consistency
downstream sensitivity, specificity, ROC AUC, balanced accuracy, PPV, NPV
patient/specimen/measurement leakage
```

For Aramis, report false negatives explicitly. Sparse PCA may remove weak localized
signals; do not select it from reconstruction error alone.

## Uncertainty Limitation

Neither transformer propagates `radial_profile_sigma`. Existing Poisson SNR belongs
to the integrated source profile, not the reconstructed profile. Do not treat it as
uncertainty for PCA-denoised output without a separately validated covariance model.
