"""Product label and paired specimen transformers."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import pandas as pd

from .._compat import BaseEstimator, TransformerMixin


class ProductStatusGroupFilter(TransformerMixin, BaseEstimator):
    """Filter rows by a product status-group column."""

    def __init__(
        self,
        allowed: Sequence[str],
        *,
        group_column: str = "product_status_group",
        reset_index: bool = True,
    ) -> None:
        self.allowed = tuple(allowed)
        self.group_column = group_column
        self.reset_index = reset_index
        self.stats_: dict[str, Any] | None = None

    def fit(self, X: pd.DataFrame, y: Any = None):
        _ = X
        _ = y
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if self.group_column not in X.columns:
            raise KeyError(f"Missing product status-group column: {self.group_column}")
        out = X.copy()
        allowed = {value.upper() for value in self.allowed}
        groups = out[self.group_column].fillna("").astype(str).str.upper()
        mask = groups.isin(allowed)
        filtered = out.loc[mask].copy()
        if self.reset_index:
            filtered.reset_index(drop=True, inplace=True)
        counts_pass = (
            filtered[self.group_column]
            .fillna("")
            .astype(str)
            .str.upper()
            .value_counts(dropna=False)
            .to_dict()
        )
        rows_fail = int(len(out) - mask.sum())
        self.stats_ = {
            "filter_type": "product_status_group",
            "group_column": self.group_column,
            "allowed": sorted(allowed),
            "rows_in": int(len(out)),
            "rows_pass": int(mask.sum()),
            "rows_fail": rows_fail,
            "rows_dropped": rows_fail,
            "counts_in": groups.value_counts(dropna=False).to_dict(),
            "counts_pass": counts_pass,
            "before_counts": groups.value_counts(dropna=False).to_dict(),
            "after_counts": counts_pass,
        }
        return filtered
