"""Frozen scientific protocol parsing and SHA-256 integrity verification."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

from pydantic import BaseModel

DEFAULT_PROTOCOL_FILENAME = "PROTOCOL.md"
DEFAULT_CHECKSUM_FILENAME = "PROTOCOL.sha256"

_VERSION_RE = re.compile(r"^Protocol Version:\s*([0-9]+\.[0-9]+\.[0-9]+)\s*$", re.MULTILINE)
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")


class ProtocolIntegrityResult(BaseModel):
    """Deterministic result of verifying the frozen protocol checksum."""

    valid: bool
    protocol_version: str | None = None
    expected_sha256: str | None = None
    actual_sha256: str | None = None
    protocol_path: str
    checksum_path: str
    message: str


def find_repo_root(start_path: Path | None = None) -> Path:
    """Locate the repository root by walking upwards for protocol/PROTOCOL.md or pyproject.toml."""
    candidates: list[Path] = []
    if start_path is not None:
        resolved = start_path.resolve()
        candidates.append(resolved if resolved.is_dir() else resolved.parent)
    candidates.append(Path.cwd().resolve())
    candidates.append(Path(__file__).resolve().parent)

    for base in candidates:
        for directory in (base, *base.parents):
            if (directory / "protocol" / DEFAULT_PROTOCOL_FILENAME).is_file():
                return directory
            if (directory / "pyproject.toml").is_file() and (directory / ".agents").is_dir():
                return directory

    raise FileNotFoundError(
        "Could not locate repository root containing protocol/PROTOCOL.md or pyproject.toml."
    )


def compute_file_sha256(path: Path, *, normalize_newlines: bool = False) -> str:
    """Compute hex SHA-256 of a file, optionally normalizing CRLF to LF."""
    raw = path.read_bytes()
    if normalize_newlines:
        raw = raw.replace(b"\r\n", b"\n")
    return hashlib.sha256(raw).hexdigest()


def compute_protocol_sha256(protocol_path: Path) -> str:
    """Compute canonical LF-normalized UTF-8 SHA-256 digest of PROTOCOL.md."""
    return compute_file_sha256(protocol_path, normalize_newlines=True)


def parse_protocol_version(protocol_path: Path) -> str:
    """Extract semantic version from the `Protocol Version: X.Y.Z` header."""
    text = protocol_path.read_text(encoding="utf-8")
    match = _VERSION_RE.search(text)
    if not match:
        raise ValueError(
            f"Missing valid 'Protocol Version: X.Y.Z' header in {protocol_path.name}."
        )
    return match.group(1)


def read_expected_sha256(checksum_path: Path) -> str:
    """Read and validate the 64-character SHA-256 hex digest from PROTOCOL.sha256."""
    content = checksum_path.read_text(encoding="utf-8").strip()
    if not content:
        raise ValueError(f"Checksum file {checksum_path.name} is empty.")
    first_token = content.splitlines()[0].strip().split()[0].lower()
    if not _HEX64_RE.match(first_token):
        raise ValueError(
            f"Invalid SHA-256 digest format in {checksum_path.name}: '{first_token}'."
        )
    return first_token


def write_protocol_checksum(protocol_dir: Path) -> str:
    """Regenerate PROTOCOL.sha256 from PROTOCOL.md (for explicit versioned protocol updates)."""
    protocol_path = protocol_dir / DEFAULT_PROTOCOL_FILENAME
    checksum_path = protocol_dir / DEFAULT_CHECKSUM_FILENAME
    parse_protocol_version(protocol_path)
    digest = compute_protocol_sha256(protocol_path)
    checksum_path.write_text(f"{digest}  {DEFAULT_PROTOCOL_FILENAME}\n", encoding="utf-8")
    return digest


def verify_protocol_integrity(protocol_dir: Path | None = None) -> ProtocolIntegrityResult:
    """Verify that PROTOCOL.md exists, has a valid version header, and matches PROTOCOL.sha256."""
    resolved_dir = (
        protocol_dir.resolve()
        if protocol_dir is not None
        else (find_repo_root() / "protocol")
    )
    protocol_path = resolved_dir / DEFAULT_PROTOCOL_FILENAME
    checksum_path = resolved_dir / DEFAULT_CHECKSUM_FILENAME

    if not protocol_path.is_file():
        return ProtocolIntegrityResult(
            valid=False,
            protocol_path=str(protocol_path),
            checksum_path=str(checksum_path),
            message=f"Protocol file not found: {protocol_path.name}",
        )

    if not checksum_path.is_file():
        return ProtocolIntegrityResult(
            valid=False,
            protocol_path=str(protocol_path),
            checksum_path=str(checksum_path),
            message=f"Protocol checksum file not found: {checksum_path.name}",
        )

    try:
        version = parse_protocol_version(protocol_path)
    except ValueError as exc:
        return ProtocolIntegrityResult(
            valid=False,
            protocol_path=str(protocol_path),
            checksum_path=str(checksum_path),
            message=str(exc),
        )

    try:
        expected = read_expected_sha256(checksum_path)
    except ValueError as exc:
        return ProtocolIntegrityResult(
            valid=False,
            protocol_version=version,
            protocol_path=str(protocol_path),
            checksum_path=str(checksum_path),
            message=str(exc),
        )

    actual = compute_protocol_sha256(protocol_path)
    if actual != expected:
        return ProtocolIntegrityResult(
            valid=False,
            protocol_version=version,
            expected_sha256=expected,
            actual_sha256=actual,
            protocol_path=str(protocol_path),
            checksum_path=str(checksum_path),
            message=(
                "Protocol integrity check FAILED: SHA-256 mismatch between "
                f"{DEFAULT_PROTOCOL_FILENAME} and {DEFAULT_CHECKSUM_FILENAME}."
            ),
        )

    return ProtocolIntegrityResult(
        valid=True,
        protocol_version=version,
        expected_sha256=expected,
        actual_sha256=actual,
        protocol_path=str(protocol_path),
        checksum_path=str(checksum_path),
        message=f"Protocol v{version} integrity verified (SHA-256 match).",
    )
