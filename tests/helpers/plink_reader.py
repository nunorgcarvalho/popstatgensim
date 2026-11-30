"""An independent minimal PLINK 1 reader for the io tests (decodes the .bed spec bit by bit)."""

from __future__ import annotations

import numpy as np


def read_bed(path, n: int, m: int) -> np.ndarray:
    """(n, m) A1 dosages decoded bit by bit from the .bed spec (255 = missing)."""
    with open(path, "rb") as fh:
        raw = fh.read()
    assert raw[:3] == bytes([0x6C, 0x1B, 0x01]), "magic / SNP-major mode"
    nb = (n + 3) // 4
    assert len(raw) == 3 + m * nb
    out = np.empty((n, m), dtype=np.uint8)
    code_to_dose = {0b00: 2, 0b10: 1, 0b11: 0, 0b01: 255}
    for j in range(m):
        block = raw[3 + j * nb: 3 + (j + 1) * nb]
        for i in range(n):
            code = (block[i // 4] >> (2 * (i % 4))) & 0b11
            out[i, j] = code_to_dose[code]
    return out


def read_text(path) -> list[list[str]]:
    """Whitespace-split rows of a text file."""
    with open(path) as fh:
        return [line.split() for line in fh]
