from __future__ import annotations

from pathlib import Path
from unittest.mock import Mock

import numpy as np

import xrd_preprocessing._h5_payloads as h5_payloads


class _TemporaryGfrm:
    name = "mocked.gfrm"

    def __init__(self) -> None:
        self.closed = False
        self.written = b""
        self.exited = False

    def __enter__(self) -> _TemporaryGfrm:
        return self

    def __exit__(self, *_args: object) -> None:
        self.exited = True

    def write(self, value: bytes) -> int:
        self.written += value
        return len(value)

    def close(self) -> None:
        self.closed = True


def test_embedded_raw_gfrm_closes_tempfile_before_reopen(monkeypatch, tmp_path: Path):
    handle = _TemporaryGfrm()
    decoder = Mock(side_effect=lambda _path: (np.ones((2, 2)), {}))
    tempfile_factory = Mock(return_value=handle)
    monkeypatch.setattr(h5_payloads.tempfile, "NamedTemporaryFile", tempfile_factory)
    monkeypatch.setattr(h5_payloads, "gfrm_to_photons", decoder)
    monkeypatch.setattr(
        h5_payloads,
        "_first_measurement_dataset_from_file",
        lambda _path, _set_idx, _dataset: np.frombuffer(b"embedded", dtype=np.uint8),
    )

    photons, metadata = h5_payloads._gfrm_to_photons_from_embedded_raw_file(
        tmp_path / "input.h5",
        1,
        "embedded.gfrm",
    )

    assert photons.shape == (2, 2)
    assert metadata["embedded_raw_file"] is True
    assert handle.closed is True
    assert handle.exited is True
    assert handle.written == b"embedded"
    tempfile_factory.assert_called_once_with(suffix=".gfrm", delete_on_close=False)
    decoder.assert_called_once_with(handle.name)


def test_raw_file_bytes_gfrm_closes_tempfile_before_reopen(monkeypatch):
    handle = _TemporaryGfrm()
    decoder = Mock(side_effect=lambda _path: (np.zeros((1, 1)), {}))
    tempfile_factory = Mock(return_value=handle)
    monkeypatch.setattr(h5_payloads.tempfile, "NamedTemporaryFile", tempfile_factory)
    monkeypatch.setattr(h5_payloads, "gfrm_to_photons", decoder)

    photons, metadata = h5_payloads._gfrm_to_photons_from_raw_file_bytes(
        np.frombuffer(b"raw-bytes", dtype=np.uint8),
        "raw.gfrm",
    )

    assert photons.shape == (1, 1)
    assert metadata["embedded_raw_file"] is True
    assert handle.closed is True
    assert handle.exited is True
    assert handle.written == b"raw-bytes"
    tempfile_factory.assert_called_once_with(suffix=".gfrm", delete_on_close=False)
    decoder.assert_called_once_with(handle.name)
