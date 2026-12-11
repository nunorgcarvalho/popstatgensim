"""Append-only columnar storage with amortized O(1) row appends (internal)."""

from __future__ import annotations

import numpy as np


def missing_value(dtype: np.dtype):
    """The fill value marking 'not set' for a dtype: NaN for floats, -1 for signed ints, else None."""
    dtype = np.dtype(dtype)
    if dtype.kind in "fc":
        return np.nan
    if dtype.kind == "i":
        return -1
    return None


def read_only(a: np.ndarray) -> np.ndarray:
    v = a.view()
    v.flags.writeable = False
    return v


class Table:
    """Named 1-d columns of equal length ``n`` inside buffers that grow by a quarter (so at most
    a fifth of a buffer is unused, and a reallocation holds 2.25 buffers, not 3).

    Views handed out by :meth:`column` cover the filled rows only and are read-only. After a
    later append reallocates a buffer, an earlier view still shows correct values for its rows.
    """

    def __init__(self, dtypes: dict[str, np.dtype]):
        self.n = 0
        self._buf = {name: np.empty(0, dtype) for name, dtype in dtypes.items()}

    @property
    def names(self) -> list[str]:
        return list(self._buf)

    def column(self, name: str) -> np.ndarray:
        return read_only(self._buf[name][: self.n])

    def raw(self, name: str) -> np.ndarray:
        """The writable filled part of a column (for owners that update rows in place)."""
        return self._buf[name][: self.n]

    def _reserve(self, n: int) -> None:
        for name, buf in self._buf.items():
            if buf.shape[0] < n:
                new = np.empty(max(n, buf.shape[0] + buf.shape[0] // 4, 16), buf.dtype)
                new[: self.n] = buf[: self.n]
                self._buf[name] = new

    def add_column(self, name: str, dtype, fill) -> None:
        buf = np.empty(max(self.n, 16), dtype)
        if self.n:
            buf[: self.n] = fill
        self._buf[name] = buf

    def append(self, columns: dict[str, np.ndarray], n_new: int) -> slice:
        """Append ``n_new`` rows; ``columns`` must give every column, already validated."""
        stop = self.n + n_new
        self._reserve(stop)
        for name, values in columns.items():
            self._buf[name][self.n : stop] = values
        rows, self.n = slice(self.n, stop), stop
        return rows
