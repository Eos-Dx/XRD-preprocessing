# FB33 research preprocessing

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
