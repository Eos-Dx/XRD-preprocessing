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

