# H5 Measurement-Set Audit

`H5MeasurementSetAuditTransformer` is an optional metadata-only stage.

It runs after H5 session selection and before detector arrays are loaded into a
DataFrame.

Pipeline position:

```text
H5 container
-> H5SessionSelectorTransformer
-> H5MeasurementSetAuditTransformer
-> H5ToDataFrameTransformer
```

Purpose:

```text
count sessions / measurement sets before heavy GFRM loading
audit product filters at H5 metadata level
verify sample-thickness and calibration metadata coverage
record which sessions will be materialized
```

This stage should not change detector data. It exists to make product
preprocessing auditable and cheap to inspect before frame decoding.

Each measurement-set row also carries PONI parsing audit fields:

```text
poni_geometry_status       valid | missing | invalid
poni_geometry_error_code   null | missing_poni | geometry_parse_failed
poni_geometry_error        null | parser error text
```

These fields are diagnostic only. Existing PONI q-range values and downstream
selection behavior remain unchanged.
