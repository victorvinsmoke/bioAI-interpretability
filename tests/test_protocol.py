"""Tests for frozen protocol versioning and SHA-256 integrity checks."""

from __future__ import annotations

import shutil
from pathlib import Path

from bioai_interp.protocol import (
    DEFAULT_CHECKSUM_FILENAME,
    DEFAULT_PROTOCOL_FILENAME,
    find_repo_root,
    verify_protocol_integrity,
    write_protocol_checksum,
)


def test_repo_protocol_integrity_passes() -> None:
    repo_root = find_repo_root()
    result = verify_protocol_integrity(repo_root / "protocol")
    assert result.valid is True
    assert result.protocol_version == "1.0.0"
    assert result.expected_sha256 == result.actual_sha256
    assert result.actual_sha256 is not None
    assert len(result.actual_sha256) == 64


def test_protocol_integrity_fails_when_altered(tmp_path: Path) -> None:
    repo_root = find_repo_root()
    proto_copy = tmp_path / "protocol"
    shutil.copytree(repo_root / "protocol", proto_copy)

    # Unaltered copy passes
    assert verify_protocol_integrity(proto_copy).valid is True

    # Single-character modification must fail deterministically
    md_path = proto_copy / DEFAULT_PROTOCOL_FILENAME
    md_path.write_text(md_path.read_text(encoding="utf-8") + " ", encoding="utf-8")

    tampered = verify_protocol_integrity(proto_copy)
    assert tampered.valid is False
    assert tampered.expected_sha256 != tampered.actual_sha256
    assert "SHA-256 mismatch" in tampered.message


def test_protocol_integrity_fails_when_checksum_missing_or_corrupt(tmp_path: Path) -> None:
    repo_root = find_repo_root()
    proto_copy = tmp_path / "protocol"
    shutil.copytree(repo_root / "protocol", proto_copy)

    sha_path = proto_copy / DEFAULT_CHECKSUM_FILENAME
    sha_path.write_text("not-a-valid-sha\n", encoding="utf-8")
    assert verify_protocol_integrity(proto_copy).valid is False

    sha_path.unlink()
    assert verify_protocol_integrity(proto_copy).valid is False

    # Explicit regeneration restores validity
    new_digest = write_protocol_checksum(proto_copy)
    restored = verify_protocol_integrity(proto_copy)
    assert restored.valid is True
    assert restored.actual_sha256 == new_digest
