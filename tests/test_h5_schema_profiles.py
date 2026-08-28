from pathlib import Path

import h5py
import pandas as pd
import pytest

from xrd_preprocessing import (
    EoscanV03H5ContainerReader,
    H5_SCHEMA_PROFILE_EOSCAN_V03,
    H5_SCHEMA_PROFILE_LEGACY_V03,
    H5ContainerReader,
    LegacyV03H5ContainerReader,
    inspect_h5_container_schema,
    list_h5_measurement_sets,
    list_h5_sessions,
)


def _add_session(
    parent: h5py.Group,
    name: str,
    *,
    producer: str,
    explicit_positions: bool,
) -> h5py.Group:
    session = parent.create_group(name)
    session.attrs.update(
        {
            "category": "SAMPLE",
            "format": "xrd-session",
            "producer_software": producer,
            "schema_version": "0.3",
            "session_uid": f"uid-{name}",
        }
    )
    sets = session.create_group("sets")
    for index in range(1, 4):
        set_group = sets.create_group(f"set_{index:03d}_sample_main")
        set_group.attrs.update(
            {
                "measurement_type_category": "SAMPLE",
                "measurement_type_name": "Sample Main",
            }
        )
        if explicit_positions:
            set_group.attrs["position"] = f"P{index}"
        set_group.create_group("acquisition").create_dataset(
            "sample_thickness",
            data=40.0 + index,
        )
    return session


def _standalone(
    path: Path,
    *,
    producer: str,
    explicit_positions: bool,
) -> Path:
    with h5py.File(path, "w") as h5:
        h5.attrs["format"] = "xrd-session"
        h5.attrs["schema_version"] = "0.3"
        _add_session(
            h5,
            "session",
            producer=producer,
            explicit_positions=explicit_positions,
        )
    return path


def test_inspection_distinguishes_legacy_and_eoscan_profiles(tmp_path: Path):
    legacy = _standalone(
        tmp_path / "legacy.h5",
        producer="omniscan-backfill",
        explicit_positions=True,
    )
    current = _standalone(
        tmp_path / "current.h5",
        producer="eoscan",
        explicit_positions=False,
    )

    assert inspect_h5_container_schema(legacy).session_profiles == (
        H5_SCHEMA_PROFILE_LEGACY_V03,
    )
    assert inspect_h5_container_schema(current).session_profiles == (
        H5_SCHEMA_PROFILE_EOSCAN_V03,
    )


def test_explicit_readers_fail_closed_on_wrong_profile(tmp_path: Path):
    legacy = _standalone(
        tmp_path / "legacy.h5",
        producer="omniscan-backfill",
        explicit_positions=True,
    )
    current = _standalone(
        tmp_path / "current.h5",
        producer="eoscan",
        explicit_positions=False,
    )

    assert len(LegacyV03H5ContainerReader(legacy).read_to_session_df()) == 1
    assert len(EoscanV03H5ContainerReader(current).read_to_session_df()) == 1
    with pytest.raises(ValueError, match="H5 schema profile mismatch"):
        LegacyV03H5ContainerReader(current).read_to_session_df()
    with pytest.raises(ValueError, match="H5 schema profile mismatch"):
        EoscanV03H5ContainerReader(legacy).read_to_session_df()


def test_auto_reader_normalizes_mixed_archive(tmp_path: Path):
    path = tmp_path / "mixed.h5"
    with h5py.File(path, "w") as h5:
        h5.attrs["format"] = "xrd-session-archive"
        h5.attrs["schema_version"] = "0.3"
        archive_group = h5.create_group("calib_test")
        _add_session(
            archive_group,
            "legacy",
            producer="omniscan-backfill",
            explicit_positions=True,
        )
        _add_session(
            archive_group,
            "current",
            producer="eoscan",
            explicit_positions=False,
        )

    identity = inspect_h5_container_schema(path)
    sessions = H5ContainerReader(path).read_to_session_df()
    measurements = list_h5_measurement_sets(path, session_df=sessions)

    assert identity.is_mixed
    assert set(identity.session_profiles) == {
        H5_SCHEMA_PROFILE_LEGACY_V03,
        H5_SCHEMA_PROFILE_EOSCAN_V03,
    }
    assert set(sessions["h5_schema_profile"]) == set(identity.session_profiles)
    legacy = measurements.loc[
        measurements["h5_schema_profile"].eq(H5_SCHEMA_PROFILE_LEGACY_V03)
    ]
    current = measurements.loc[
        measurements["h5_schema_profile"].eq(H5_SCHEMA_PROFILE_EOSCAN_V03)
    ]
    assert legacy["position"].tolist() == ["P1", "P2", "P3"]
    assert legacy["position_source"].isna().all()
    assert current["position"].tolist() == ["P1", "P2", "P3"]
    assert set(current["position_source"]) == {"ordered_three_sample_main_sets"}


def test_session_listing_exposes_normalized_profile(tmp_path: Path):
    path = _standalone(
        tmp_path / "current.h5",
        producer="eoscan",
        explicit_positions=False,
    )

    rows = list_h5_sessions(path)

    assert rows["h5_schema_profile"].tolist() == [H5_SCHEMA_PROFILE_EOSCAN_V03]


def test_reader_enriches_external_session_manifest_with_profile(tmp_path: Path):
    path = _standalone(
        tmp_path / "current.h5",
        producer="eoscan",
        explicit_positions=False,
    )
    manifest = pd.DataFrame({"session_path": ["/session"]})

    rows = H5ContainerReader(path, h5_session_df=manifest).read_to_session_df()

    assert rows["h5_schema_profile"].tolist() == [H5_SCHEMA_PROFILE_EOSCAN_V03]
