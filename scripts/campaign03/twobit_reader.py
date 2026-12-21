#!/usr/bin/env python3
"""Minimal pure-Python reader for UCSC `.2bit` genome archives (no external C deps).

Supports standard 32-bit `.2bit` files (signature 0x1A412743, both little- and
big-endian), N-blocks, fast O(log M) interval masking, and exact reverse complement
for minus-strand genomic windows.
"""

from __future__ import annotations

import bisect
import struct
from pathlib import Path

_TWOBIT_SIG = 0x1A412743
_BASE_TABLE = ("T", "C", "A", "G")
_COMP_TRANS = str.maketrans("ACGTNacgtn", "TGCANtgcan")

# Precompute byte -> 4-char DNA string LUT for fast decoding.
_BYTE_LUT = [
    _BASE_TABLE[(b >> 6) & 3]
    + _BASE_TABLE[(b >> 4) & 3]
    + _BASE_TABLE[(b >> 2) & 3]
    + _BASE_TABLE[b & 3]
    for b in range(256)
]


def revcomp(seq: str) -> str:
    """Return exact Watson-Crick reverse complement preserving N."""
    return seq.translate(_COMP_TRANS)[::-1]


class TwoBitReader:
    """Read-only indexed reader for UCSC `.2bit` reference genome files."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._fh = self.path.open("rb")
        header = self._fh.read(16)
        if len(header) != 16:
            self._fh.close()
            raise ValueError(f"Truncated .2bit header: {self.path}")

        sig_le = struct.unpack("<I", header[:4])[0]
        if sig_le == _TWOBIT_SIG:
            self._endian = "<"
        elif struct.unpack(">I", header[:4])[0] == _TWOBIT_SIG:
            self._endian = ">"
        else:
            self._fh.close()
            raise ValueError(f"Invalid .2bit signature in {self.path}: 0x{sig_le:08x}")

        version, seq_count, _reserved = struct.unpack(self._endian + "III", header[4:16])
        if version != 0:
            self._fh.close()
            raise ValueError(f"Unsupported .2bit version {version} in {self.path}")

        self._index: dict[str, int] = {}
        for _ in range(seq_count):
            name_len_raw = self._fh.read(1)
            if not name_len_raw:
                raise ValueError("Unexpected EOF reading .2bit index.")
            name_len = name_len_raw[0]
            name = self._fh.read(name_len).decode("ascii")
            offset = struct.unpack(self._endian + "I", self._fh.read(4))[0]
            self._index[name] = offset

        self._meta_cache: dict[str, tuple[int, list[int], list[int], int]] = {}

    def close(self) -> None:
        if not self._fh.closed:
            self._fh.close()

    def __enter__(self) -> TwoBitReader:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    @property
    def chroms(self) -> list[str]:
        return list(self._index.keys())

    def _get_seq_meta(self, chrom: str) -> tuple[int, list[int], list[int], int]:
        if chrom in self._meta_cache:
            return self._meta_cache[chrom]
        if chrom not in self._index:
            raise KeyError(f"Chromosome {chrom!r} not found in {self.path}")
        e = self._endian
        self._fh.seek(self._index[chrom])
        dna_size = struct.unpack(e + "I", self._fh.read(4))[0]
        n_block_count = struct.unpack(e + "I", self._fh.read(4))[0]
        if n_block_count:
            n_starts = list(struct.unpack(e + f"{n_block_count}I", self._fh.read(4 * n_block_count)))
            n_sizes = list(struct.unpack(e + f"{n_block_count}I", self._fh.read(4 * n_block_count)))
        else:
            n_starts, n_sizes = [], []
        mask_block_count = struct.unpack(e + "I", self._fh.read(4))[0]
        if mask_block_count:
            # Skip soft-mask block arrays (we always return uppercase DNA).
            self._fh.seek(8 * mask_block_count, 1)
        _reserved = self._fh.read(4)
        dna_offset = self._fh.tell()
        meta = (dna_size, n_starts, n_sizes, dna_offset)
        self._meta_cache[chrom] = meta
        return meta

    def chrom_size(self, chrom: str) -> int:
        return self._get_seq_meta(chrom)[0]

    def fetch(self, chrom: str, start: int, end: int) -> str:
        """Fetch uppercase DNA over 0-based half-open `[start, end)`."""
        if end < start:
            raise ValueError(f"Invalid interval [{start}, {end}) for {chrom}")
        dna_size, n_starts, n_sizes, dna_offset = self._get_seq_meta(chrom)
        if start < 0 or end > dna_size:
            raise IndexError(f"Interval [{start}, {end}) out of bounds for {chrom} (size {dna_size})")
        if start == end:
            return ""

        first_byte = start // 4
        last_byte = (end - 1) // 4
        n_bytes = last_byte - first_byte + 1
        self._fh.seek(dna_offset + first_byte)
        raw = self._fh.read(n_bytes)
        if len(raw) != n_bytes:
            raise OSError(f"Short read on {chrom}:{start}-{end}")

        chars = "".join(_BYTE_LUT[b] for b in raw)
        offset_in_first = start - first_byte * 4
        seq = chars[offset_in_first : offset_in_first + (end - start)]

        if n_starts:
            idx = bisect.bisect_right(n_starts, start) - 1
            if idx < 0:
                idx = 0
            seq_list: list[str] | None = None
            n_len = len(n_starts)
            while idx < n_len and n_starts[idx] < end:
                b_start = n_starts[idx]
                b_end = b_start + n_sizes[idx]
                if b_end > start:
                    if seq_list is None:
                        seq_list = list(seq)
                    ov_s = max(b_start, start) - start
                    ov_e = min(b_end, end) - start
                    for k in range(ov_s, ov_e):
                        seq_list[k] = "N"
                idx += 1
            if seq_list is not None:
                seq = "".join(seq_list)

        return seq

    def fetch_padded(self, chrom: str, start: int, end: int, pad_char: str = "N") -> str:
        """Fetch `[start, end)` padding out-of-bounds edges with `pad_char`."""
        dna_size = self.chrom_size(chrom)
        left_pad = max(0, -start)
        right_pad = max(0, end - dna_size)
        s = max(0, start)
        e = min(dna_size, end)
        core = self.fetch(chrom, s, e) if s < e else ""
        return (pad_char * left_pad) + core + (pad_char * right_pad)
