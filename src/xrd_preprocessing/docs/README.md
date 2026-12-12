# XRD Preprocessing Docs

Start here:

```text
00_preprocessing_pipeline.md                 full preprocessing order and product boundary
01_h5_session_selection.md                   H5-level filtering before detector arrays load
02_h5_measurement_set_audit.md               optional H5 metadata-only audit stage
03_h5_to_dataframe.md                        H5 container reader and DataFrame materialization
04_product_labels_and_dataframe_filters.md   reusable product label and DataFrame filters
05_faulty_pixels.md                          detector mask creation
06_azimuthal_integration.md                  pyFAI integration, PONI, thickness correction
07_snr.md                                    Poisson SNR calculation and SNRFilter
08_patient_specimen_validity.md              post-SNR patient/specimen validity rules
09_q_range_normalization.md                  q-range normalization
10_radial_profile_value_filter.md            optional product signal gate
12_fb27_handoff.md                           SD7DB and W5N research recipes and replay
90_gfrm_converter.md                         Bruker GFRM decode and EOS photon conversion
91_container_raw_gfrm_requirement.md         RAW GFRM requirement for H5 producers
92_agbh_monochromaticity.md                  AgBH monochromaticity QC
93_radial_profile_snapshots.md               optional radial-profile pipeline snapshots
99_product_development_questions.md          open product/research questions
```

## Boundary

`xrd_preprocessing` does not decide product inclusion policy.

Product repositories decide:

```text
cohort
dates
batches
K-alpha/K-beta policy
AgBH/HBH quality policy
labels
model target
```

`xrd_preprocessing` applies explicit reader, filter, integration, SNR, and
normalization commands supplied by product code or user code.

## Statistics

Transformers may keep internal `stats_` for sklearn-style inspection.

For reusable audit reports prefer explicit statistics helpers:

```text
faulty_pixel_statistics(df)
gfrm_photon_statistics(photons, metadata)
snr_filter_statistics(before_df, after_df)
agbh_filter_statistics(before_df, after_df)
h5_filter_statistics(before_df, after_df)
```

## Beta API Notes

Current beta API uses explicit names only:

```text
SNRTransformer(snr_method="poisson")
calculate_snr(..., snr_method="poisson")
read_gfrm_as_photons(save=False)
save_gfrm_as_npy(...) for explicit materialization
gfrm_photon_statistics(...) for GFRM photon diagnostics
trapz_compat(...) in xrd_preprocessing.numeric
```
