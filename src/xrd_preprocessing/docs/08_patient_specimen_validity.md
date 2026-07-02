# Patient And Specimen Validity

`PatientSpecimenValidityFilter` runs after SNR filtering.

Pipeline position:

```text
AzimuthalIntegration
-> SNRTransformer
-> SNRFilter
-> PatientSpecimenValidityFilter
```

Reason:

```text
first remove low-quality measurements
then decide whether a specimen / patient still has enough valid measurements
```

Typical product settings:

```text
one-to-many:
  min_measurements_per_specimen = 1
  min_specimens_per_patient = 1

one-to-one:
  min_measurements_per_specimen = 1
  min_specimens_per_patient = 2
```

The exact thresholds are product policy. `xrd_preprocessing` only applies the
explicit settings supplied by product YAML or code.

