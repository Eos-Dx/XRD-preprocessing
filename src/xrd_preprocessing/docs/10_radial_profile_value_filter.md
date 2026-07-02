# Radial Profile Value Filter

`RadialProfileValueFilter` is an optional product signal gate.

Pipeline position:

```text
QRangeValueNormalizer
-> RadialProfileValueFilter
-> product-specific model input
```

Purpose:

```text
inspect a specific q position
reject rows whose normalized profile value is too low or too high
remove obvious empty / air / failed-signal measurements
```

Example product policy:

```text
q_value_nm_inv = 14.0
threshold = 2.0
op = ">"
```

This filter should be used only when the product defines a clear physical or
quality-control reason for the selected q value and threshold.

