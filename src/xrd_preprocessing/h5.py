"""Compatibility facade for Eos-Dx H5 metadata selection and DataFrame loading.

Public imports remain stable here. Implementation is split by responsibility in
private/common, session, measurement, payload, reader, and legacy modules.
"""

from ._h5_common import (
    CALIBRANT_THICKNESS_COLUMN,
    CALIBRANT_THICKNESS_MAX_MM,
    CALIBRANT_THICKNESS_MIN_MM,
    H5SessionFilter,
    calibrant_thickness_h5_filters,
)
from .h5_measurements import (
    filter_h5_measurement_sets,
    h5_filter_statistics,
    h5_measurement_set_counts,
    list_h5_measurement_stage_sets,
    list_h5_measurement_sets,
)
from .h5_reader import H5ContainerReader, h5_to_df
from .h5_sessions import (
    filter_h5_session_df,
    filter_h5_sessions,
    list_h5_sessions,
)

__all__ = [
    "CALIBRANT_THICKNESS_COLUMN",
    "CALIBRANT_THICKNESS_MAX_MM",
    "CALIBRANT_THICKNESS_MIN_MM",
    "H5ContainerReader",
    "H5SessionFilter",
    "calibrant_thickness_h5_filters",
    "filter_h5_measurement_sets",
    "filter_h5_session_df",
    "filter_h5_sessions",
    "h5_filter_statistics",
    "h5_measurement_set_counts",
    "h5_to_df",
    "list_h5_measurement_stage_sets",
    "list_h5_measurement_sets",
    "list_h5_sessions",
]
