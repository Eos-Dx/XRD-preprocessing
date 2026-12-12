"""Offline replay of the private training and transfer feature tables. No fitting."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd

from xrd_preprocessing.fb27_models import FrozenFB27


def _read(bundle, name):
    manifest = json.loads((bundle / "manifest.json").read_text())["sha256"]
    path = bundle / name
    if sha256(path.read_bytes()).hexdigest() != manifest[name]:
        raise ValueError(f"Checksum mismatch: {name}")
    return pd.read_csv(path, float_precision="round_trip")


def verify(runtime, archive):
    for route, directory in [
        ("SD7DB", "aramina_fb27_sd7db_bpm104_407135a8d749"),
        ("W5N", "aramina_fb27_w5n_bpm104_0b262066fd97"),
    ]:
        model = FrozenFB27(runtime, route=route)
        bundle = archive / directory
        gold = _read(bundle, "evaluation_predictions.csv")
        seen = set()
        for cohort, file, n in [
            ("BPM104", "training_features.csv", 104),
            ("transfer66", "delta_features.csv", 66),
        ]:
            rows = _read(bundle, file).set_index("patientId")
            selected = (gold.evaluation == "TT on all") & (gold.cohort == cohort)
            ref = gold[selected].set_index("patientId")
            if (
                not rows.index.is_unique
                or not ref.index.is_unique
                or len(rows) != n
                or set(rows.index) != set(ref.index)
                or seen.intersection(rows.index)
            ):
                raise ValueError(f"Unexpected or overlapping roster: {cohort}")
            seen.update(rows.index)
            ref = ref.loc[rows.index]
            got = model.predict_features(rows)
            if (
                cohort == "BPM104"
                and model.recipe.training_cutoff(ref.y, ref.score) != model.threshold
            ):
                raise ValueError("Archived training cutoff does not match the ROC rule")
            np.testing.assert_array_equal(got.threshold, ref.threshold)
            np.testing.assert_array_equal(got.decision, ref.decision)
            np.testing.assert_allclose(
                got.positive_score, ref.score, atol=1e-12, rtol=0
            )
            error = (got.positive_score - ref.score).abs().max()
            print(
                f"{route} {cohort}: {n} decisions match, max score difference {error:.3g}"
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runtime", type=Path)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    verify(args.runtime, args.archive)
