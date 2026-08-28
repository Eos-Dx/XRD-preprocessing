# H5 To DataFrame

`H5ContainerReader` reads selected Eos-Dx container v0.3 sessions into
DataFrames. `h5_to_df` is a compatibility wrapper around this reader.

## v0.3 Metadata Profiles

The historical and current Human-1 containers both declare
`schema_version=0.3`. The version number did not change, but two metadata
profiles exist:

```text
v0.3-legacy-explicit
  producer: omniscan-backfill or equivalent legacy export
  positions: explicit set position=P1/P2/P3
  calibrant thickness: commonly archive-group calibrant_thickness_mm

v0.3-eoscan-native
  producer: EOSCAN
  positions: three ordered Sample Main sets may omit position
  calibrant thickness: linked Silver Behenate acquisition metadata
```

Session profile controls position interpretation. Calibrant thickness is
resolved independently: explicit archive metadata has priority; otherwise one
unambiguous linked Silver Behenate acquisition is used for either profile.

For archives grouped by calibration, the normalized product linkage is:

```text
archive calibration_session_uid -> linked_agbh_session_uid
```

The source `calibration_session_uid` is retained for audit. Product K-beta
exclusions should use `linked_agbh_session_uid`; date fallback remains only for
containers where no calibration linkage exists.

The default reader detects the profile per session. This is required because a
single combined archive can contain both profiles:

```python
from xrd_preprocessing import H5ContainerReader, inspect_h5_container_schema

identity = inspect_h5_container_schema("combined_archive.h5")
reader = H5ContainerReader("combined_archive.h5", schema_profile="auto")
calibration_df, measurement_df = reader.read()
```

Every session and measurement row contains one normalized audit field:

```text
h5_schema_profile = v0.3-legacy-explicit
h5_schema_profile = v0.3-eoscan-native
```

Explicit readers are available for standalone or homogeneous containers. They
fail closed when the selected sessions use another profile:

```python
from xrd_preprocessing import (
    EoscanV03H5ContainerReader,
    LegacyV03H5ContainerReader,
)

legacy = LegacyV03H5ContainerReader("legacy_session.h5")
current = EoscanV03H5ContainerReader("current_session.h5")
```

Use the auto reader for mixed archives. Both adapters produce the same
downstream DataFrame contract; product filtering and model input do not depend
on the source profile.

Standalone `xrd-session` files and combined `xrd-session-archive` files are
opened directly with `h5py`. Archive sessions are not copied to temporary
standalone files.

Product rule for original GFRM mode:

```text
container v0.3 must contain RAW GFRM artifacts
measurement_data is produced by gfrm_to_photons
stored NumPy arrays are not the product source of truth
```

EOSCAN backfill archive product rule:

```text
measurement_data is produced from measurements/*/raw_file through gfrm_to_photons
raw_file contains original vendor GFRM bytes
/raw/data is the Fabio-decoded ADU matrix and is diagnostic, not product input
```

## API

```python
from xrd_preprocessing import (
    H5ContainerReader,
    H5MeasurementSetAuditTransformer,
    H5PoniGeometryCalculatorTransformer,
    H5SessionFilter,
    H5SessionSelectorTransformer,
    H5ToDataFrameTransformer,
    filter_h5_sessions,
    h5_to_df,
)

reader = H5ContainerReader(
    "session.nxs.h5",
    raw_root="path/to/raw-gfrm-artifacts",
)
calibration_df, measurement_df = reader.read()
```

For a combined archive with product/user supplied H5 filters:

```python
reader = H5ContainerReader(
    "data/product-aramis-data/combined_archive.h5",
    data_preference="gfrm",
    drop_missing_sample_thickness=True,
    h5_filters=[
        H5SessionFilter("session_uid", op="not_in", values=excluded_session_ids),
        H5SessionFilter("specimen_status", op="in", values=["BENIGN", "CANCER"]),
        H5SessionFilter("poni_q_max_nm_inv", op=">=", value=23.0),
        H5SessionFilter("h5_sample_all_sets_have_thickness", op="==", value=True),
    ],
    session_category="SAMPLE",
    set_category="SAMPLE",
    max_sessions=10,
)
session_df = reader.read_to_session_df()
measurement_df = reader.read_to_measurement_df()
```

Compatibility API:

```python
calibration_df, measurement_df = h5_to_df("session.nxs.h5", data_preference="gfrm")
```

Reader methods:

```text
read_to_session_df()          session metadata only; no detector frames
read_to_measurement_set_df()  measurement-set metadata only; no detector frames
read_to_calibration_df()      calibration rows only
read_to_measurement_df()      non-calibration measurement rows only
read()                        (calibration_df, measurement_df)
```

To inspect archive metadata without loading detector arrays:

```python
selected_sessions = filter_h5_sessions(
    "data/product-aramis-data/combined_archive.h5",
    [
        H5SessionFilter("specimen_status", op="in", values=["BENIGN", "CANCER"]),
        H5SessionFilter("poni_q_max_nm_inv", op=">=", value=23.0),
        H5SessionFilter("h5_sample_all_sets_have_thickness", op="==", value=True),
    ],
    session_category="SAMPLE",
)
```

Details are documented in
[`01_h5_session_selection.md`](01_h5_session_selection.md).

Transformer manifest API for product pipelines:

```python
geometry = H5PoniGeometryCalculatorTransformer()
manifest = geometry.fit_transform("combined_archive.h5")

selector = H5SessionSelectorTransformer(
    filters=[
        H5SessionFilter("session_uid", op="not_in", values=excluded_session_ids),
        H5SessionFilter("poni_q_max_nm_inv", op=">=", value=23.0),
        H5SessionFilter("h5_sample_all_sets_have_thickness", op="==", value=True),
    ],
    session_category="SAMPLE",
)
manifest = selector.fit_transform(manifest)

audit = H5MeasurementSetAuditTransformer(
    stage_filters={"after_h5_filters": selector.filters},
    session_category="SAMPLE",
    set_category="SAMPLE",
)
manifest = audit.fit_transform(manifest)

reader = H5ToDataFrameTransformer(
    data_preference="gfrm",
    drop_missing_sample_thickness=True,
    session_category="SAMPLE",
    set_category="SAMPLE",
)
measurement_df = reader.fit_transform(manifest)
```

`H5ToDataFrameTransformer` passes the selected manifest `session_df` to
`h5_to_df`, so detector arrays are loaded only for selected H5 sessions.
The selected manifest is fail-closed: its paths must be unique groups present
in the same H5 source, and selected/resolved session counts must match.

Supported container identity:

```text
schema_version = 0.3
format = xrd-session
format = xrd-session-archive
```

Strict product defaults:

```text
data_preference = gfrm
convert_gfrm = True
require_clinical_ids = True
```

If a measurement set does not resolve to a `.gfrm` artifact, `h5_to_df` raises
`FileNotFoundError`.

Backfill diagnostic ADU mode:

```text
data_preference = raw
measurement_data_source = container_raw_data
```

Use this only to inspect the Fabio-decoded ADU matrix stored in `/raw/data`.
Product preprocessing should use `data_preference="gfrm"` so embedded
`measurements/*/raw_file` bytes go through `gfrm_to_photons`.

Preferred H5-level thickness availability filter:

```python
H5SessionFilter("h5_sample_all_sets_have_thickness", op="==", value=True)
```

Safety-net measurement-level thickness filter:

```text
drop_missing_sample_thickness = True
```

This excludes measurement sets when none of these fields contains a positive
numeric value:

```text
sample_thickness_mm
sample_thickness
thickness_raw_mm
```

Thickness command boundary:

```text
one measurement point has one sample thickness
one row in measurement_df represents one measured point/set
if that row has no sample thickness, its q axis cannot be corrected
xrd_preprocessing drops it only when drop_missing_sample_thickness=True
product decides whether to drop, flag, or stop before azimuthal integration
```

calibrant/reference thickness:

```text
calibrant/reference thickness can differ between calibration sessions
this value should be stored in the H5 container metadata
preferred standardized column: calibrant_thickness_mm
if the archive-group field is absent, use the linked calibration session
Silver Behenate acquisition sample_thickness
product-specific AGBH/HBH reliability policy lives outside xrd_preprocessing
```

Product rule:

```text
do not infer calibrant thickness from free-text paths in product runs
store explicit calibrant_thickness_mm in H5/product metadata
apply product-specific safety ranges before azimuthal integration
```

In combined archive containers grouped by calibration, `calibrant_thickness_mm` may
be stored on the archive/calibration group. `xrd_preprocessing` promotes this
attribute to a first-class `calibrant_thickness_mm` DataFrame column while preserving
the original `archive_group_calibrant_thickness_mm` audit column. If the promoted
attribute is absent, the reader derives the same field only from one unambiguous
`Silver Behenate` set in the linked calibration session and records
`calibrant_thickness_source` and `calibrant_thickness_rule`.

Some EOSCAN archives store exactly three ordered `Sample Main` sets without an
explicit position field. For this schema only, the reader maps acquisition order to
`P1`, `P2`, and `P3` and records
`position_source=ordered_three_sample_main_sets`. Other missing-position layouts are
marked `UNSPECIFIED` and remain available for explicit product filtering.

K-beta/protocol metadata boundary:

```text
product owns day/date, K-alpha/K-beta, protocol, batch, quality, and cohort policy
xrd_preprocessing only applies explicit H5SessionFilter/ColumnValueFilter commands
example product-owned H5 fields: spectrum_status, protocol_status,
calibration_quality_status, product_selection_status, product_batch_id,
patientId, specimenId
```

Product metadata belongs outside `xrd_preprocessing`:

```text
controlled product JSON
H5 metadata
reviewed product manifest
```

If K-beta/batch metadata is absent from H5, the product may add it before
dataset construction or use an explicit reviewed patientId/specimenId manifest.

The safety-net filter runs inside `h5_to_df` before the row is returned to
`measurement_df`. Prefer H5-level selection first when the container exposes
the needed metadata. The count is stored in:

```python
measurement_df.attrs["dropped_missing_sample_thickness"]
```

Reason:

```text
sample thickness is required to correct the effective detector distance
effective detector distance defines the real q positions in azimuthal integration
without thickness, the integrated intensity would be mapped onto wrong q values
```

## Data Source

Product output:

```text
measurement_data_source = gfrm_to_photons
measurement_data_source = embedded_raw_file_gfrm_to_photons
measurement_data        = photon image from GFRM
gfrm_path               = resolved GFRM path
gfrm_conversion_metadata
```

Backfill diagnostic ADU output:

```text
measurement_data_source = container_raw_data
measurement_data        = /sets/<set>/raw/data
raw_data                = /sets/<set>/raw/data
gfrm_path               = original file_path metadata
```

Stored arrays are preserved as decoded products:

```text
raw_data
processed_data
```

They are not used as product `measurement_data`.

## Key Columns

Common output columns:

```text
source_file
id
meas_name
patientId
specimenId
metadata
processing_config
detector_measurements
ponifile
measurement_data
measurement_data_source
raw_data
processed_data
gfrm_data
gfrm_path
gfrm_conversion_metadata
archive_group
archive_session_name
archive_session_path
calibration_session_uid
```

Clinical ID mapping:

```text
patientId  <- /session/sample/patient_name
specimenId <- /session/sample/name
```

If measurement rows do not contain valid `patientId` and `specimenId`,
`h5_to_df` raises `ValueError`.

## Conversion Boundary

Before DataFrame creation:

```text
H5 session attrs are listed
H5SessionFilter is applied
archive session groups are selected
detector frames are not loaded
```

During `h5_to_df`:

```text
selected session is opened through eosdx-container
external .gfrm or embedded raw_file is converted through gfrm_to_photons
one row per selected set becomes calibration_df or measurement_df
```

After `h5_to_df`:

```text
ColumnValueFilter and MetadataFilter operate on DataFrame rows
```

If integrated data already exists in the container, it is also exposed:

```text
q_range
radial_profile_data
radial_profile_sigma
integration_*
```

The product preprocessing path still starts from RAW GFRM.
