# XRD-preprocessing

Lightweight preprocessing toolkit extracted from `xrd-analysis`.

Core scope:

- simple faulty-pixel detection and mask creation
- simple one-detector azimuthal integration via `pyFAI`
- q-range profile normalization
- Poisson-only signal-to-noise ratio in dB from pyFAI sigma
- AgBH monochromaticity QC scoring from calibration profiles
- reusable metadata and SNR row filters
- sklearn-style product transformers for H5 reading, product metadata columns,
  paired-group filters, q-range metadata, and final column selection
- reusable preprocessing YAML template/contract, loader API, and YAML pipeline
  builder
- experimental smoothed-PCA and sparse-PCA profile denoisers

Standard product preprocessing order:

```text
H5 container
-> H5PoniGeometryCalculatorTransformer(PONI metadata only; adds session-level q coverage)
-> H5SessionSelectorTransformer(product/user supplied attrs: date/status/PONI q/thickness availability)
-> H5MeasurementSetAuditTransformer(optional metadata-only stage counts)
-> H5ToDataFrameTransformer(drop_missing_sample_thickness=True)
-> ProductColumnBuilder / ProductStatusGroupFilter(product label policy)
-> FaultyPixelDetector
-> AzimuthalIntegration(error_model="poisson", thickness_reference_column="calibrant_thickness_mm")
-> SNRTransformer(snr_method="poisson")
-> SNRFilter(min_snr_db=18.0)
-> PatientSpecimenValidityFilter
-> QRangeValueNormalizer(q_min=6.7, q_max=7.1, statistic="median")
-> RadialProfileValueFilter(optional product signal gate)
```

Experimental PCA denoising:

```python
from xrd_preprocessing import (
    SmoothedPCAProfileTransformer,
    SparsePCAProfileTransformer,
)

# Fit on training profiles only. Outputs are new columns; source profiles and
# the canonical product preprocessing route remain unchanged.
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

Smoothed PCA implements the roughness-penalized generalized eigenproblem from
Chen et al., Analytical Chemistry 2005, 77, 6563-6570. Sparse PCA uses an L1
component penalty and is a separate comparator. Both methods require identical,
aligned q grids between fitting and transformation. Neither method is enabled
in the canonical product pipeline by default. Recompute downstream metrics and
validate peak preservation, artifacts, patient/specimen leakage, and Aramis
false negatives before any controlled pipeline change.

Product preprocessing requires container v0.3 with original RAW GFRM artifacts.
`measurement_data` is produced from `gfrm_to_photons`; stored NumPy arrays are
not the product source of truth.

Detailed module docs start at:

```text
src/xrd_preprocessing/docs/README.md
```

Thickness contract:

```text
one measurement point has one sample thickness
missing sample thickness means no correct azimuthal integration
calibrant/reference thickness can differ between calibration sessions
calibrant/reference thickness should be present in H5/product metadata as calibrant_thickness_mm
AzimuthalIntegration can use thickness_reference_column="calibrant_thickness_mm"
product-specific AGBH/HBH reliability policy lives outside xrd_preprocessing
```

Transformer contract:

```text
v0.1.7-beta product movement should be expressed as transformers
every DataFrame-changing product step should support fit_transform
H5SessionSelectorTransformer returns a manifest with archive_path, all_session_df, selected session_df, and h5_filters
H5MeasurementSetAuditTransformer adds stage count DataFrames without loading detector arrays
H5ToDataFrameTransformer can consume that manifest and materialize only selected H5 sessions
functions remain available for low-level direct use
XRD-preprocessing owns reusable YAML templates/contracts
product repositories own concrete YAML/JSON rules and compose XRD-preprocessing transformers
load_preprocessing_config(...) validates concrete configs against the reusable contract
build_pipeline_from_config(...) builds sklearn Pipeline from YAML pipeline.steps
```

Statistics contract:

```text
transformers may keep internal stats_ for sklearn-style inspection
human/product audit reports should prefer explicit statistics helpers
examples: faulty_pixel_statistics, snr_filter_statistics, agbh_filter_statistics,
gfrm_photon_statistics, h5_filter_statistics
```

YAML pipeline contract:

```yaml
pipeline:
  steps:
    - name: h5_to_df
      transformer: H5ToDataFrameTransformer
      params:
        data_preference:
          $ref: raw_data.source
    - name: keep_columns
      transformer: KeepColumnsTransformer
      params:
        columns:
          $concat:
            - $ref: metadata.output_columns
            - $ref: product_settings.output_columns
```

Each `transformer` must be in the explicit XRD-preprocessing transformer
registry. Concrete product YAMLs require a non-empty `pipeline.steps`, but
choose their own transformer order. The bundled pipeline template is a
reference route, not a fixed sequence. Transformer input requirements are
validated by the transformer at execution time. `$ref` resolves values from the
loaded config after `extends` is merged. `extends` can be one YAML file or an
ordered list of YAML files; later files override earlier files. `$concat`
appends resolved lists and scalars; use it when a shared base owns common
output columns and a product adds its own columns.

Transformer module layout:

```text
xrd_preprocessing.transformers.h5        H5 selection/audit/reader transformers
xrd_preprocessing.transformers.metadata  product columns, q-range, required columns, joblib output
xrd_preprocessing.transformers.labels    product status-group and paired-patient filters
xrd_preprocessing.transformers.profiles  lightweight synthetic radial-profile transformer
```

Bundled preprocessing template:

```text
src/xrd_preprocessing/configs/preprocessing_config_template.yaml
  reusable preprocessing policy template

src/xrd_preprocessing/configs/preprocessing_pipeline_config_template.yaml
  executable product pipeline template
```

Concrete product YAML requirements:

```text
raw_data.source: gfrm
raw_data.allowed_sources: [gfrm]
calibrant thickness range: within 2.0 to 40.0 mm and identical in filters/integration
snr.method: poisson
snr.min_snr_db: 18.0
pipeline.steps: non-empty declared route; each transformer validates its inputs
```

Start reusable settings from `preprocessing_config_template.yaml`. Start a
runnable product route from `preprocessing_pipeline_config_template.yaml`.

Protocol/spectrum boundary:

```text
xrd_preprocessing does not decide which measurements a product uses
product owns days, cohort, protocol, K-alpha/K-beta, batch, quality, and label policy
xrd_preprocessing applies explicit filters supplied by product/user
product metadata lives outside the library in controlled JSON/H5 attrs/manifests
example product-owned fields: spectrum_status, protocol_status,
calibration_quality_status, product_selection_status, patientId, specimenId
```

H5-level filtering rule:

```text
If a filter can be computed from H5 attrs/metadata/PONI without loading frames,
apply it through H5SessionFilter before h5_to_df.
Examples: started_at, specimen_status, patientId/specimenId, side,
poni_q_max_nm_inv, biopsy, h5_sample_all_sets_have_thickness.
```

Open product-development questions:

```text
How does sample-thickness measurement error propagate into real q-position error?
How does X-ray beam position / beam-center error propagate into real q-position error?
Which product-owned metadata fields will each product provide for protocol/batch selection?
Which product-owned metadata fields will represent AGBH/HBH measurement reliability?
What geometry-error bounds should become product preprocessing QC thresholds?
```

Question details:

```text
src/xrd_preprocessing/docs/99_product_development_questions.md
```

Environment:

```bash
conda env create -f environment.yml
conda activate eosproduct
pytest
```

Pip-only:

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
python -m pip install -e ".[dev]"
pytest
```

Parity checks against local `xrd-analysis`:

```bash
PYTHONPATH=/Users/sad/dev/xrd-analysis/src:src pytest -q
```

Examples:

```bash
python examples/01_h5_session_filter_demo.py --required-q-max 23
marimo run examples/05_faulty_pixel_detection_demo.py
```

Key docs:

```text
src/xrd_preprocessing/docs/00_preprocessing_pipeline.md
src/xrd_preprocessing/docs/01_h5_session_selection.md
src/xrd_preprocessing/docs/02_h5_measurement_set_audit.md
src/xrd_preprocessing/docs/03_h5_to_dataframe.md
src/xrd_preprocessing/docs/04_product_labels_and_dataframe_filters.md
src/xrd_preprocessing/docs/05_faulty_pixels.md
src/xrd_preprocessing/docs/06_azimuthal_integration.md
src/xrd_preprocessing/docs/07_snr.md
src/xrd_preprocessing/docs/08_patient_specimen_validity.md
src/xrd_preprocessing/docs/09_q_range_normalization.md
src/xrd_preprocessing/docs/10_radial_profile_value_filter.md
src/xrd_preprocessing/docs/11_principal_component_denoising.md
src/xrd_preprocessing/docs/90_gfrm_converter.md
src/xrd_preprocessing/docs/91_container_raw_gfrm_requirement.md
src/xrd_preprocessing/docs/92_agbh_monochromaticity.md
src/xrd_preprocessing/docs/93_radial_profile_snapshots.md
src/xrd_preprocessing/docs/99_product_development_questions.md
```
