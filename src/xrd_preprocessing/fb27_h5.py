"""Reviewed v0.3 Sample Main input for the Aramina FB27 research handoff."""

import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline

from .azimuthal import _adjust_integrator_distance, _copy_integrator_from_poni_text
from .h5 import _session_metadata_row, h5_to_df
from .polar import PolarTransformer
from .polar_fb import PolarFBTransformer
from .polar_fb33 import FB27_Q_BOUNDS


def fb27_pipeline():
    """Unfitted projection and fit stages, after reviewed scan selection and masking."""
    return make_pipeline(
        PolarTransformer(q_bounds=FB27_Q_BOUNDS),
        PolarFBTransformer(
            n_coefficients=27,
            radial_basis="dirichlet_dc",
            normalization="q7",
            handoff_arithmetic=True,
        ),
    )


def _side(value):
    side = str(value).strip().upper()
    if side in ("L", "LEFT"):
        return "LEFT"
    if side in ("R", "RIGHT"):
        return "RIGHT"
    raise ValueError("A verified LEFT or RIGHT side is required")


def _calibrant_mm(session, sessions):
    linked = [
        item["session_uid"]
        for item in json.loads(session["dependencies"][()])
        if item.get("role") == "calibration"
    ]
    if len(linked) != 1 or linked[0] not in sessions:
        raise ValueError("Expected one linked calibration session")
    agbh = [
        group
        for group in sessions[linked[0]]["sets"].values()
        if "silver behenate"
        in str(group.attrs.get("measurement_type_name", "")).lower()
    ]
    if len(agbh) != 1:
        raise ValueError("Expected one linked AgBH set")
    t = agbh[0]["acquisition/sample_thickness"]
    value = float(t[()])
    if t.attrs.get("units") != "mm" or not np.isfinite(value) or value <= 0:
        raise ValueError("Expected positive AgBH calibration thickness in mm")
    return value


def _reviewed_sessions(path, patient_id, biopsy_side, scan_ids):
    if (
        not isinstance(patient_id, str)
        or not patient_id.strip()
        or len(patient_id) > 160
    ):
        raise ValueError("Expected a patient ID")
    if (
        not isinstance(scan_ids, (list, tuple))
        or not 4 <= len(scan_ids) <= 24
        or any(
            not isinstance(s, str) or not s.strip() or len(s) > 160 for s in scan_ids
        )
        or len(set(scan_ids)) != len(scan_ids)
    ):
        raise ValueError("Provide 4-24 unique, reviewed Sample Main scan IDs")
    biopsy_side = _side(biopsy_side)
    rows, roles = [], {}
    with h5py.File(path) as h5:
        if (
            h5.attrs.get("schema_version") != "0.3"
            or h5.attrs.get("format") not in {"xrd-session", "xrd-session-archive"}
            or "sessions" not in h5
        ):
            raise ValueError("Expected reviewed v0.3 H5 with /sessions wrappers")
        sessions = {}
        for wrapper in h5["sessions"].values():
            session = wrapper["session"]
            uid = str(session.attrs["session_uid"])
            if uid in sessions:
                raise ValueError("Duplicate session UID")
            sessions[uid] = session
        for session in sessions.values():
            if session.attrs.get("category") != "SAMPLE":
                continue
            selected = [
                str(group.attrs["set_uid"])
                for group in session["sets"].values()
                if group.attrs.get("measurement_type_name") == "Sample Main"
                and str(group.attrs.get("set_uid")) in scan_ids
            ]
            if not selected:
                continue
            row = _session_metadata_row(
                file_path=path, container_attrs=dict(h5.attrs), session=session
            )
            if row.get("patientId") != patient_id:
                raise ValueError("Scan belongs to a different patient")
            role = _side(row.get("side")) == biopsy_side
            flag = str(row.get("biopsy", "")).strip().lower()
            if flag in {"true", "1", "false", "0"} and role != (flag in {"true", "1"}):
                raise ValueError("Biopsy side conflicts with H5 metadata")
            for uid in selected:
                if uid in roles:
                    raise ValueError("Duplicate scan UID in H5")
                roles[uid] = role
            row["calibrant_thickness_mm"] = _calibrant_mm(session, sessions)
            rows.append(row)
    if (
        roles.keys() != set(scan_ids)
        or min(list(roles.values()).count(b) for b in (True, False)) < 2
    ):
        raise ValueError("All reviewed scans and >=2 scans per breast required")
    return pd.DataFrame(rows), np.array([roles[uid] for uid in scan_ids])


def _reviewed_mask(row):
    """Replay isolated_header_full_scale_q2_23_contrast100_v1; no dilation."""
    image = np.asarray(row.measurement_data, dtype=float)
    metadata = row.gfrm_conversion_metadata
    fields = ("gain_adu_per_photon", "baseline_adu", "full_scale")
    if metadata is None or any(k not in metadata for k in fields):
        raise ValueError("Missing full-scale/gain metadata")
    gain, baseline, ceiling = (float(metadata[k]) for k in fields)
    if (
        not np.isfinite([gain, baseline, ceiling]).all()
        or gain <= 0
        or ceiling <= baseline
    ):
        raise ValueError("Invalid full-scale/gain metadata")
    thickness = (float(row.sample_thickness_mm), float(row.calibrant_thickness_mm))
    if image.ndim != 2 or not np.isfinite(thickness).all() or min(thickness) <= 0:
        raise ValueError("Missing detector frame or positive recorded thickness")
    mask = ~np.isfinite(image)
    full = ~mask & np.isclose(image * gain + baseline, ceiling, rtol=0, atol=0.01)
    if not full.any():
        return mask
    # This independent copy is for the mask only. The projection uses the original PONI.
    ai = _copy_integrator_from_poni_text(str(row.ponifile))
    _adjust_integrator_distance(ai, *thickness)
    q = ai.array_from_unit(image.shape, unit="q_nm^-1")
    if not np.isfinite(q[full]).all():
        raise ValueError("Nonfinite q at a full-scale pixel")
    for y, x in zip(*np.where(full), strict=True):
        patch = np.s_[max(0, y - 1) : y + 2, max(0, x - 1) : x + 2]
        if not 2 <= q[y, x] <= 23 or full[patch].sum() > 1:
            continue
        neighbors = image[patch][~(mask[patch] | full[patch])]
        if len(neighbors) >= 3 and image[y, x] > 100 * max(np.median(neighbors), 1.0):
            mask[y, x] = True
    return mask


def reviewed_fb27_frames(path, *, patient_id, biopsy_side, scan_ids):
    """Read exactly one externally reviewed exam, in the requested scan order."""
    path = Path(path)
    sessions, roles = _reviewed_sessions(path, patient_id, biopsy_side, scan_ids)
    _, raw = h5_to_df(
        path,
        h5_session_df=sessions,
        session_category="SAMPLE",
        set_category="SAMPLE",
        data_preference="gfrm",
        require_clinical_ids=False,
        drop_missing_sample_thickness=False,
    )
    selected = raw.loc[raw.set_uid.isin(scan_ids)].set_index("set_uid", drop=False)
    if not selected.index.is_unique or set(selected.index) != set(scan_ids):
        raise ValueError("H5 reader did not return precisely the reviewed scans")
    selected = selected.loc[list(scan_ids)]
    masked = selected.assign(
        faulty_pixel_mask=[_reviewed_mask(row) for row in selected.itertuples()]
    )
    fitted = fb27_pipeline().fit_transform(masked)
    return tuple(fitted.polar_fb_frame), roles
