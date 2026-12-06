# Polar Fourier-Bessel research preprocessing

For new pipelines, configure two independent stages after standard acquisition
QC and before final column selection:

```yaml
- name: polar
  transformer: PolarTransformer
  params:
    q_bounds: [2.0, 23.0]
- name: polar_fb
  transformer: PolarFBTransformer
  params:
    n_coefficients: 27
    radial_basis: dirichlet_dc
    normalization: q7
```

`PolarTransformer` uses the recorded calibration, thickness and faulty-pixel
mask to produce `polar_map`: a 90 x 100 intensity grid, its axes and pyFAI
weights. Cells with zero weight remain unmeasured. `PolarFBTransformer` reads
that map and appends `polar_fb_frame` without reintegrating the detector.

`n_coefficients` is the total, split equally into the m=0, cos(2phi) and
sin(2phi) blocks. For example, 24, 27, 30 and 33 give 8, 9, 10 and 11 terms
per block. The m=0 block starts with a constant; the rest of that block uses
J0, and both angular blocks use J2. The fit requires sufficient measured
support and full numerical rank. A different count or q range defines a
different representation, not a drop-in replacement for a trained model.
The same map can be reused with `fit_polar_fb(map, n_coefficients=27)` or
processed with several FB stages using distinct output columns.

Set `propagate_photon_noise: true` on `PolarTransformer` to retain the
measured-cell pyFAI pixel split and conditional Poisson pixel variances.
`PolarFBTransformer` then attaches `photon_covariance` to its frame without
changing the fitted coefficients. This uses the shared `robustness_protocol`
adapter, preserves cross-bin terms from split pixels, and propagates the
Q7 or J0 divisor. The option fails if the split map cannot reproduce pyFAI's
signal and variance. It treats detector input as Poisson-equivalent counts
with a one-count variance floor; it does not estimate gain, shared calibration
error, or tissue heterogeneity. Equal averaging needs no extra dependency.

The fixed-size stages below remain available to replay legacy configurations.
In particular, the historical FB33 contract used q = 1.5 to 23 inverse nm
and pyFAI-expanded angular edges; the general stage uses nominal angular edges.

## Legacy FB33 contract

Run `PolarFB33Transformer` after acquisition, mask, geometry, and profile quality
checks and before the final column selection. The existing integrated profile and
eligibility rules are unchanged. Detector intensities are binned with pyFAI into
90 azimuth bins and 100 radial bins over 1.5-23 nm^-1, using the existing mask and
half-thickness PONI correction. Empty polar cells do not enter the fit. No missing
sector is copied or used as an observation.

The 33 real coefficients are ordered in three 11-term blocks: m=0, m=2 cosine,
and m=2 sine. The m=0 block contains a constant followed by ten radial J0 modes;
each m=2 block has eleven J2 modes. The basis is averaged over each polar bin.
Fit uses weighted least squares on measured cells (pyFAI normalization weights)
and rejects incomplete radial support or a rank-deficient fit.

Each scan is scaled after fitting:

- `q7`: median of the reconstructed measured-sector profile in 6.7-7.1 nm^-1.
- `j0`: annular mean over 2-23 nm^-1, computed from the m=0 block with q dq
  weights. This is not a measurement of incident photon flux or a single
  coefficient.

`extract_fb33_features` uses one bilateral exam at a time, with at least two
scans per breast. `S13A` projects reconstructed intensities onto measured sectors
before computing the 13 Kubitsky profile features and four fitted A-fraction
summaries. Its secondary historical profile-level references are preserved.
`FBF17` evaluates quadratic forms and band/transport kernels against the
coefficients, using common angular support across scans. Its final four features
summarize the high-q/peak ratio, not the fitted A fraction. The reduced
`S13C` and `FBF9C` routes require an explicit ordered 13- or 9-feature panel.
Fit or distribution failures in the historical recipes can yield missing feature
values; any imputation must be fitted on training cases only.

This is an opt-in research representation, not a change to a frozen product
pipeline or evidence of clinical performance.
## Basis selection and FB27 compatibility

The two-stage example reproduces the historical `PolarFB27Transformer` fit
with the same geometry and options. With `normalization: q7`, the divisor is
the median of the reconstructed **measured-sector** profile at q = 6.7 to 7.1
inverse nm. `j0` remains an explicit alternative.

The fit is identical for both options apart from the positive radial roots:
`dirichlet_dc` uses zeros of J_m, `dini` uses zeros of J'_m. Both retain the
constant m=0 term and use the same coefficient ordering. Radial basis values
are averaged with q dq, azimuthal values over
each bin, and the same weight/SVD contract applies. The implementation uses no
mirror fill, angular interpolation or inferred detector observations.
`PolarFBFrame.reconstruct()` marks unmeasured cells as NaN. Store the polar
grid, coefficient count, radial basis and normalization with model lineage.
Coefficients and references computed in one basis cannot be consumed by a
model fitted in the other.
