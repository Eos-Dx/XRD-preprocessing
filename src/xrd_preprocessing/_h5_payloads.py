"""Private H5 payload access and GFRM decoding helpers."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
from typing import Any

import h5py
import numpy as np

from ._h5_common import _decode, _first_child_by_prefix
from .gfrm import gfrm_to_photons


def _open_container_reader(file_path: Path):
    try:
        from container import open_container
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "eosdx-container is required for v0.3 H5 reading. "
            "Install /Users/sad/dev/container into the active environment."
        ) from exc
    return open_container(file_path, validate=False)


def _resolve_file_path(
    value: str | None,
    *,
    container_path: Path,
    raw_root: str | Path | None,
) -> Path | None:
    if not value:
        return None
    candidate = Path(value)
    if candidate.is_absolute() and candidate.exists():
        return candidate

    roots = []
    if raw_root is not None:
        roots.append(Path(raw_root))
    roots.append(container_path.parent)
    for root in roots:
        direct = root / candidate
        if direct.exists():
            return direct
        by_name = next(root.rglob(candidate.name), None) if root.exists() else None
        if by_name is not None and by_name.exists():
            return by_name
    return None


def _first_gfrm_path_from_measurements(
    measurements: list[dict[str, Any]],
    *,
    container_path: Path,
    raw_root: str | Path | None,
) -> Path | None:
    for measurement in measurements:
        source = measurement.get("file_path")
        if source and str(source).lower().endswith(".gfrm"):
            resolved = _resolve_file_path(
                str(source),
                container_path=container_path,
                raw_root=raw_root,
            )
            if resolved is not None:
                return resolved
    return None


def _set_dataset_from_file(
    file_path: Path,
    set_idx: int,
    rel_path: str,
) -> np.ndarray | str | None:
    with h5py.File(file_path, "r") as h5:
        session = h5.get("session")
        if session is None:
            return None
        sets = session.get("sets")
        set_group = _first_child_by_prefix(sets, f"set_{set_idx:03d}_")
        if set_group is None or rel_path not in set_group:
            return None
        obj = set_group[rel_path]
        if isinstance(obj, h5py.Dataset):
            return _decode(obj[()])
        return None


def _first_measurement_dataset_from_file(
    file_path: Path,
    set_idx: int,
    dataset_name: str,
) -> np.ndarray | str | None:
    with h5py.File(file_path, "r") as h5:
        session = h5.get("session")
        if session is None:
            return None
        sets = session.get("sets")
        set_group = _first_child_by_prefix(sets, f"set_{set_idx:03d}_")
        if set_group is None:
            return None
        measurements = set_group.get("measurements")
        if measurements is None:
            return None
        for measurement_name in sorted(measurements):
            measurement = measurements[measurement_name]
            if dataset_name in measurement and isinstance(
                measurement[dataset_name], h5py.Dataset
            ):
                return _decode(measurement[dataset_name][()])
    return None


def _json_set_dataset_from_file(
    file_path: Path,
    set_idx: int,
    rel_path: str,
    default: Any = None,
) -> Any:
    data = _set_dataset_from_file(file_path, set_idx, rel_path)
    if data is None:
        return default
    return json.loads(data)


def _decode_embedded_gfrm(
    raw_bytes: bytes,
    source_path: str | None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Decode embedded GFRM bytes after releasing Windows file locking."""
    with tempfile.NamedTemporaryFile(suffix=".gfrm", delete_on_close=False) as handle:
        handle.write(raw_bytes)
        handle.close()
        photons, metadata = gfrm_to_photons(handle.name)
    metadata.update(
        {
            "source": "embedded measurement raw_file",
            "source_file": source_path,
            "source_path": source_path,
            "embedded_raw_file": True,
        }
    )
    return photons, metadata


def _gfrm_to_photons_from_embedded_raw_file(
    file_path: Path,
    set_idx: int,
    source_path: str | None,
) -> tuple[np.ndarray, dict[str, Any]] | None:
    raw_file = _first_measurement_dataset_from_file(file_path, set_idx, "raw_file")
    if raw_file is None:
        return None
    raw_bytes = np.asarray(raw_file, dtype=np.uint8).tobytes()
    return _decode_embedded_gfrm(raw_bytes, source_path)


def _gfrm_to_photons_from_raw_file_bytes(
    raw_file: Any,
    source_path: str | None,
) -> tuple[np.ndarray, dict[str, Any]] | None:
    if raw_file is None:
        return None
    raw_bytes = np.asarray(raw_file, dtype=np.uint8).tobytes()
    return _decode_embedded_gfrm(raw_bytes, source_path)
