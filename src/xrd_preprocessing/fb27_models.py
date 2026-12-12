"""Opt-in, nonclinical SD7DB/W5N recipes and replay of the original handoff."""

from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .fb27_features import extract_fb27_features, fb27_feature_columns
from .fb27_h5 import reviewed_fb27_frames

# The hashes and cutoffs identify one prior handoff, never a new training run.
_NORMAL_SHA = "6bd78c3461dd14dcb010fd795a63e1ffeec81ae42ef01d76d571909de8afa7d4"
_CENTER_SHA = "969a55c2fc0e3ec238e8c6770a865876275e01c3ef7a088cb939324d7d3f37a7"
_HANDOFF = {
    "SD7DB": (
        "407135a8d74946b274400f1528828bfc9bbf0a24fc46fba78129e59d8e21ab34",
        0.38624947885664385,
    ),
    "W5N": (
        "0b262066fd973b88859b2ab683e854c3d9314fc008f0cac0ce516daa8a692e73",
        0.4129052590158392,
    ),
}


def _verified(path, expected):
    content = path.read_bytes()
    if sha256(content).hexdigest() != expected:
        raise ValueError(f"FB27 handoff checksum mismatch: {path.name}")
    return BytesIO(content)


@dataclass(frozen=True)
class FB27Recipe:
    """Dataset-independent recipe. No weights, labels or operating cutoff are fitted."""

    route: str

    def __post_init__(self):
        fb27_feature_columns(self.route)

    @property
    def columns(self):
        return fb27_feature_columns(self.route)

    def matrix(self, rows: pd.DataFrame):
        """One indexed patient per row; do not infer inputs from other columns."""
        if (
            rows.empty
            or not rows.index.is_unique
            or rows.index.hasnans
            or not rows.columns.is_unique
            or not set(self.columns) <= set(rows)
            or (
                "patientId" in rows
                and not rows.index.equals(pd.Index(rows["patientId"]))
            )
        ):
            raise ValueError("Expected unique patient index and declared FB27 columns")
        x = rows[list(self.columns)].to_numpy(dtype=float)
        if not np.isfinite(x).all():
            raise ValueError("Nonfinite FB27 features")
        return x

    def new_estimator(self):
        """Unfitted template only. Fit the scaler inside each training partition."""
        return make_pipeline(
            StandardScaler(),
            LogisticRegression(
                C=0.3,
                class_weight="balanced",
                max_iter=5000,
                solver="lbfgs",
                tol=1e-4,
                fit_intercept=True,
            ),
        )

    @staticmethod
    def training_cutoff(labels: pd.Series, scores: pd.Series):
        """Original ROC rule, for a future fit's training patients only."""
        if (
            not labels.index.equals(scores.index)
            or not labels.index.is_unique
            or labels.index.hasnans
            or labels.isna().any()
            or set(labels) != {0, 1}
            or not scores.between(0, 1).fillna(False).all()
        ):
            raise ValueError("Expected aligned training scores and both binary classes")
        fpr, tpr, cuts = roc_curve(labels.to_numpy(int), scores.to_numpy(float))
        eligible = np.flatnonzero(tpr >= 0.95)
        return float(cuts[eligible[np.argmin(fpr[eligible])]])


class FrozenFB27:
    """Read-only replay API for one of the two checksum-pinned research fits."""

    def __init__(self, runtime, *, route):
        self.recipe = FB27Recipe(route)
        runtime = Path(runtime)
        self._normal = np.load(
            _verified(runtime / "normal_fb27.npy", _NORMAL_SHA), allow_pickle=False
        )
        self._normal.flags.writeable = False
        self._center = None
        if route == "W5N":
            center = np.load(
                _verified(runtime / "w5n_center.npy", _CENTER_SHA), allow_pickle=False
            )
            if not np.allclose(center, self._normal.mean(axis=0), rtol=0, atol=1e-12):
                raise ValueError("W5N center does not match the NORMAL bank")
            center.flags.writeable = False
            self._center = center
        checksum, _ = _HANDOFF[route]
        self._estimator = joblib.load(
            _verified(runtime / route / "model.joblib", checksum)
        )
        if self._estimator.n_features_in_ != len(self.recipe.columns) or list(
            self._estimator.classes_
        ) != [0, 1]:
            raise ValueError("Incompatible frozen estimator")

    @property
    def threshold(self):
        return _HANDOFF[self.recipe.route][1]

    def predict_features(self, rows: pd.DataFrame):
        scores = self._estimator.predict_proba(self.recipe.matrix(rows))[:, 1]
        return pd.DataFrame(
            {
                "positive_score": scores,
                "threshold": self.threshold,
                "decision": scores >= self.threshold,
            },
            index=rows.index,
        )

    def features(self, frames, biopsied):
        frames = tuple(frames)
        if any(getattr(f, "handoff_profile", None) is None for f in frames):
            raise ValueError(
                "Frozen replay requires the handoff arithmetic of fb27_pipeline()"
            )
        return extract_fb27_features(
            frames,
            biopsied,
            self._normal,
            route=self.recipe.route,
            normal_center=self._center,
        )


def score_reviewed_h5(path, *, runtime, patient_id, biopsy_side, scan_ids):
    """Score both archived research fits; no automatic QC, exclusion or retraining."""
    frames, roles = reviewed_fb27_frames(
        path, patient_id=patient_id, biopsy_side=biopsy_side, scan_ids=scan_ids
    )
    scores, features = {}, {}
    for route in _HANDOFF:
        model = FrozenFB27(runtime, route=route)
        row = model.features(frames, roles)
        features.update(row)
        scores[route] = model.predict_features(
            pd.DataFrame([row], index=[patient_id])
        ).to_dict("records")[0]
    return {
        "status": "research_only",
        "input": "reviewed_h5_without_automatic_qc",
        "scan_counts": {
            "biopsied": int(roles.sum()),
            "contralateral": int((~roles).sum()),
        },
        "models": scores,
        "features": features,
    }
