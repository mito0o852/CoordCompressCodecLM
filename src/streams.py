"""Compact persistence for large integer token streams."""

from __future__ import annotations

from array import array
from pathlib import Path
import sys
from typing import Sequence


def write_ids(path: str | Path, ids: Sequence[int]) -> None:
    """Write non-negative token IDs as portable little-endian uint32 values."""

    if any(token_id < 0 or token_id > 0xFFFFFFFF for token_id in ids):
        raise ValueError("token IDs must fit in uint32")
    values = array("I", ids)
    if values.itemsize != 4:
        raise RuntimeError("this Python build does not provide 32-bit unsigned arrays")
    if sys.byteorder != "little":
        values.byteswap()
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("wb") as handle:
        values.tofile(handle)


def read_ids(path: str | Path) -> list[int]:
    """Read a token stream written by :func:`write_ids`."""

    source = Path(path)
    if source.stat().st_size % 4:
        raise ValueError(f"invalid token stream length: {source}")
    values = array("I")
    with source.open("rb") as handle:
        values.fromfile(handle, source.stat().st_size // 4)
    if values.itemsize != 4:
        raise RuntimeError("this Python build does not provide 32-bit unsigned arrays")
    if sys.byteorder != "little":
        values.byteswap()
    return list(values)
