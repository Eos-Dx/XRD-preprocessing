# FB27: SD7DB and W5N research contracts

The two recipes define the transformations and estimator, not a new cohort.
The separate replay API reads the private 2026-12-03 handoff. No training
data, patient identifiers, NORMAL reference vectors or fitted artifacts are
distributed with this package. This opt-in path does not replace the product
pipeline. It is for retrospective research, not autonomous diagnosis.

## From reviewed H5 to one row per patient

Install the `fb27` extra for the SD7DB convex projection. Supply the reviewed
patient ID, biopsy side and ordered list of 4-24 unique Sample Main set UIDs.
The v0.3 H5 must contain at least two selected scans on each breast. The reader
rejects missing scans, mixed patients, conflicting known biopsy flags and
missing geometry. No automatic quality selection, side inference, replacement
measurements or class assignment is performed.

```python
from xrd_preprocessing import extract_fb27_features
from xrd_preprocessing.fb27_h5 import reviewed_fb27_frames
from xrd_preprocessing.fb27_models import FB27Recipe, score_reviewed_h5

frames, roles = reviewed_fb27_frames(
    h5_path, patient_id=patient_id, biopsy_side=side, scan_ids=reviewed_ids
)
for route in ("SD7DB", "W5N"):
    recipe = FB27Recipe(route)
    row = extract_fb27_features(frames, roles, normal_bank, route=route)
    assert tuple(row) == recipe.columns
    pipeline = recipe.new_estimator()  # unfitted; no dataset or cutoff chosen
```

1. Read GFRM frames, use PONI with the recorded sample and linked silver
   behenate thicknesses. Mask nonfinite and isolated full-scale pixels using
   `isolated_header_full_scale_q2_23_contrast100_v1`. No dilation.
2. `fb27_pipeline()` runs `PolarTransformer` followed by
   `PolarFBTransformer(n_coefficients=27, radial_basis="dirichlet_dc",
   normalization="q7", handoff_arithmetic=True)`. The 90 azimuth by 100 radial
   grid covers 2-23 nm^-1. Fit only measured cells, weighted by pyFAI
   normalization. The scaled design must have rank 27 at an SVD cutoff of 1e-8.
3. Columns are nine radial terms each, in order: constant angular mode
   (including DC), cos(2 phi), sin(2 phi). Project the reconstructed intensity
   over measured sectors and divide both the coefficients and the profile by
   the median projected intensity in 6.7-7.1 nm^-1. The opt-in arithmetic
   preserves the original radial quadrature and summation order. Generic FB
   defaults, Dini fits and photon propagation are unchanged.
4. Use equal scan weights within each breast. Boolean roles mark the
   biopsied side, not the anatomical left side. Supply an independent NORMAL
   scan bank in the same 27 coordinates. Its donors must not overlap the
   evaluated patients. The caller must verify this from the donor manifest.

## Feature order

| Position | SD7DB | W5N |
|---|---|---|
| 1 | Variance-scaled profile gap, 2 <= q < 15 | Variance-scaled bilateral coefficient gap |
| 2 | Contralateral median I(19.5-20.5) / peak I(13.5-14.5) | Contralateral squared mass outside radial index 0 in the three blocks |
| 3 | Bilateral profile Wasserstein distance, 2-23 | Bilateral blockwise Wasserstein distance |
| 4 | Root mean square profile gap, 2 <= q < 15 | Biopsied vector to NORMAL center, blockwise Wasserstein |
| 5 | Bilateral profile Wasserstein distance, 7.5-23 | Contralateral vector to NORMAL center, blockwise Wasserstein |
| 6 | Mean biopsied scan distance to NORMAL center | |
| 7 | Mean biopsied scan distance to closed NORMAL convex hull | |

SD7DB smooths reconstructed scan profiles with an 11-bin cubic Savitzky-Golay
filter. The ratio and Wasserstein windows use the original window-specific
smoothing and secondary reference where available. Positions 6 and 7 average
Euclidean distances **after** measuring them for each biopsied scan. Distance
to the closed hull is zero for a point inside it.

W5N uses coefficients directly after Q7. For each mean vector, square its
unit-length coefficients. Compute transport along the nine radial positions
within each angular block, then average the three distances with weights
proportional to the smaller mass in each corresponding block. There is no
transport between angular blocks.

## Fixed replay versus future fitting

```python
result = score_reviewed_h5(
    h5_path, runtime=runtime_dir, patient_id=patient_id,
    biopsy_side=side, scan_ids=reviewed_ids,
)
```

The runtime directory must contain `normal_fb27.npy`, `w5n_center.npy`
and `SD7DB/model.joblib` and `W5N/model.joblib`. The loader checks pinned
SHA-256 digests before deserialization. The archive used BPM104: 61 positive
(cancer, precancer or atypical) and 43 biopsy-benign. This endpoint is not
a BI-RADS split. Only these historical fits use the following inclusive
cutoffs: SD7DB 0.38624947885664385; W5N 0.4129052590158392.

Run the offline feature-table regression check from the repository root:

```sh
python examples/verify_fb27_handoff.py /path/to/runtime /path/to/aramina_fb27_candidate_freeze
```

The check compares 104 training and 66 separate transfer rows per route
against archived scores and decisions. It does not evaluate new performance.
On the original reviewed H5 roster (618 scans), both routes reproduced all
104 decisions of the handoff H5 source in the same local environment.
One W5N score was exactly at cutoff in the archived **feature table** but
2.89e-15 below cutoff in **both H5 implementations**. Preserve this distinction:
do not round scores, shift the threshold or force a label to resolve the tie.

For a new study, supply the endpoint, cohort, patient-level partitions and
reference provenance separately. Use `recipe.matrix(rows)` with unique patient
IDs as the index. Fit a new StandardScaler and class-balanced L2 logistic
regression (C=0.3, LBFGS, 5000 iterations maximum) inside each training
partition. `recipe.training_cutoff(labels, scores)` selects the lowest
false-positive rate at training sensitivity >=95% on the ROC curve.
Do not use test patients to choose it or reuse the archived numerical
cutoffs. Track the full preprocessing and training run together in MLflow.
