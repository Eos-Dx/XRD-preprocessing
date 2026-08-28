"""H5 v0.3 metadata profiles and reader routing."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import h5py


H5_SCHEMA_PROFILE_AUTO = "auto"
H5_SCHEMA_PROFILE_LEGACY_V03 = "v0.3-legacy-explicit"
H5_SCHEMA_PROFILE_EOSCAN_V03 = "v0.3-eoscan-native"
H5_SCHEMA_PROFILES = (
    H5_SCHEMA_PROFILE_LEGACY_V03,
    H5_SCHEMA_PROFILE_EOSCAN_V03,
)


@dataclass(frozen=True)
class H5ContainerSchema:
    """Container identity plus session-level metadata profiles."""

    schema_version: str
    container_format: str
    session_profiles: tuple[str, ...]

    @property
    def is_mixed(self) -> bool:
        return len(self.session_profiles) > 1


def _decode(value: Any) -> Any:
    if isinstance(value, bytes):
        return value.decode("utf-8")
    return value.item() if hasattr(value, "item") else value


def _sample_sets(session: h5py.Group) -> list[h5py.Group]:
    sets = session.get("sets")
    if not isinstance(sets, h5py.Group):
        return []
    sample_sets = []
    for set_group in sets.values():
        if not isinstance(set_group, h5py.Group):
            continue
        category = str(
            _decode(
                set_group.attrs.get(
                    "measurement_type_category",
                    set_group.attrs.get("category", ""),
                )
            )
        ).upper()
        if category == "SAMPLE":
            sample_sets.append(set_group)
    return sample_sets


def detect_h5_session_profile(session: h5py.Group) -> str:
    """Identify legacy explicit metadata or native EOSCAN v0.3 layout."""
    producer = str(_decode(session.attrs.get("producer_software", ""))).lower()
    if producer == "eoscan" or "protocol_snapshot" in session:
        return H5_SCHEMA_PROFILE_EOSCAN_V03
    if "backfill" in producer:
        return H5_SCHEMA_PROFILE_LEGACY_V03

    sample_sets = _sample_sets(session)
    positions = [str(_decode(group.attrs.get("position", ""))).strip() for group in sample_sets]
    if sample_sets and all(positions):
        return H5_SCHEMA_PROFILE_LEGACY_V03
    if len(sample_sets) == 3 and not any(positions):
        names = {
            str(_decode(group.attrs.get("measurement_type_name", ""))).strip().lower()
            for group in sample_sets
        }
        if names == {"sample main"}:
            return H5_SCHEMA_PROFILE_EOSCAN_V03

    return H5_SCHEMA_PROFILE_LEGACY_V03


def normalize_h5_schema_profile(profile: str) -> str:
    normalized = str(profile).strip().lower()
    allowed = (H5_SCHEMA_PROFILE_AUTO, *H5_SCHEMA_PROFILES)
    if normalized not in allowed:
        raise ValueError(
            f"Unsupported H5 schema profile {profile!r}; expected one of {allowed}."
        )
    return normalized


def _container_sessions(
    h5: h5py.File,
    container_format: str,
) -> list[h5py.Group]:
    if container_format == "xrd-session":
        session = h5.get("session")
        return [session] if isinstance(session, h5py.Group) else []
    sessions = []
    for archive_group in h5.values():
        if not isinstance(archive_group, h5py.Group):
            continue
        sessions.extend(
            child for child in archive_group.values() if isinstance(child, h5py.Group)
        )
    return sessions


def inspect_h5_container_schema(path: str | Path) -> H5ContainerSchema:
    """Inspect version and all session profiles without loading detector frames."""
    with h5py.File(path, "r") as h5:
        version = str(_decode(h5.attrs.get("schema_version", "")))
        container_format = str(_decode(h5.attrs.get("format", "")))
        if version != "0.3" or container_format not in {
            "xrd-session",
            "xrd-session-archive",
        }:
            raise ValueError(
                "Unsupported container format: "
                f"schema_version={version!r}, format={container_format!r}"
            )
        profiles = tuple(
            sorted(
                {
                    detect_h5_session_profile(session)
                    for session in _container_sessions(h5, container_format)
                }
            )
        )
    return H5ContainerSchema(
        schema_version=version,
        container_format=container_format,
        session_profiles=profiles,
    )
