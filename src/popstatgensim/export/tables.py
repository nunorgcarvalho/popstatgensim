"""Delimited-table output shared by every writer, and the pair and segment row helpers.

`write_delimited` is the one place text tables are formatted (delimiter, header, missing value,
float format), so every table of an export follows the layout's codes.

Pairwise and segment tables (relatedness, IBD) name both samples of each row. `pair_columns`
turns global indices into the export's ids and puts each pair in a canonical order, and
`segment_columns` does the same for segment rows and adds the chromosome label and the
first/last exported variant of each segment.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Mapping
from pathlib import Path

import numpy as np

#: Rows formatted and written at a time; bounds the memory of a table write.
CHUNK_ROWS = 200_000

__all__ = ["write_delimited", "format_column", "write_rows", "pair_order", "pair_columns", "segment_columns"]


def format_column(col, missing: str, float_format: str | Callable | None = None) -> list[str]:
    """(n,) column as strings: ints as integers, floats as their shortest exact repr (or
    ``float_format``, a format spec like ``".6g"`` or a callable), NaN as ``missing``, strings
    as they are (None as ``missing``)."""
    a = np.asarray(col)
    if a.dtype.kind == "b":
        return [str(int(v)) for v in a.tolist()]
    if a.dtype.kind in "iu":
        return [str(v) for v in a.tolist()]
    if a.dtype.kind == "f":
        fmt = (float_format if callable(float_format) else
               (lambda v: format(v, float_format)) if float_format else repr)
        return [fmt(v) if np.isfinite(v) else missing for v in a.astype(np.float64).tolist()]
    return [missing if v is None else str(v) for v in a.tolist()]


def write_rows(fh, names, columns, *, sep: str = "\t", missing: str = "NA",
               float_format: str | Callable | None | Mapping = None,
               chunk_rows: int | None = None) -> None:
    """Write the rows of ``columns`` (one array per name) to the open text file ``fh``, in
    chunks of ``chunk_rows`` rows, so only a chunk is held as Python strings at a time.

    ``float_format`` is one format for all columns or a mapping name -> format (see
    `format_column`). A value containing ``sep`` or a newline raises ``ValueError``.
    """
    chunk = chunk_rows or CHUNK_ROWS
    arrays = [np.asarray(c) for c in columns]
    n = len(arrays[0]) if arrays else 0
    for lo in range(0, n, chunk):
        cols = []
        for name, a in zip(names, arrays):
            ff = float_format.get(name) if isinstance(float_format, Mapping) else float_format
            c = format_column(a[lo:lo + chunk], missing, ff)
            if any(sep in v or "\n" in v for v in c):
                raise ValueError(f"column {name!r} has a value containing the delimiter")
            cols.append(c)
        fh.write("".join([sep.join(row) + "\n" for row in zip(*cols)]))


def write_delimited(path, columns: Mapping[str, np.ndarray], *, sep: str = "\t",
                    header: bool = True, header_prefix: str = "", missing: str = "NA",
                    float_format: str | Callable | None = None) -> Path:
    """Write ``columns`` (name -> (n,) array, in order) as a delimited text table.

    Parameters
    ----------
    sep : str
        Delimiter (``"\\t"``, ``","`` or ``" "``).
    header : bool
        Write the column names first.
    header_prefix : str
        Prepended to the header line (``"#"`` for ``.pvar``/``.psam``).
    missing : str
        Written for NaN floats and None strings.
    float_format : str or callable, optional
        See `format_column`.

    Returns
    -------
    Path
        The path written (parent directories are created).
    """
    path = Path(os.fspath(path))
    path.parent.mkdir(parents=True, exist_ok=True)
    names = [str(k) for k in columns]
    n = None
    for name, col in columns.items():
        if np.ndim(col) != 1:
            raise ValueError(f"column {name!r} must be one-dimensional")
        if n is None:
            n = len(col)
        elif len(col) != n:
            raise ValueError(f"column {name!r} has {len(col)} rows, expected {n}")
        if sep in str(name) or (sep != "," and any(ch.isspace() for ch in str(name))):
            raise ValueError(f"column name {name!r} contains the delimiter or whitespace")
    tmp = path.with_name(path.name + ".tmp")  # a failed write leaves no partial table
    try:
        with open(tmp, "w", encoding="utf-8", newline="") as fh:
            if header:
                fh.write(header_prefix + sep.join(names) + "\n")
            write_rows(fh, names, list(columns.values()), sep=sep, missing=missing,
                       float_format=float_format)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()
    return path


def pair_order(ctx, i, j, order: str = "sample") -> tuple[np.ndarray, np.ndarray]:
    """Canonical order of sample pairs ``(i, j)`` (global indices of exported samples).

    Returns ``(rows, swap)``: the row order to write the pairs in, and a bool mask (over the
    input pairs) of pairs whose two members are swapped so the first comes first.

    ``order``:

    * ``"sample"``: the member that comes first in the genotype files is first, and rows are
      sorted by (first, second) file position, as KING writes its tables;
    * ``"string"``: ID1 <= ID2 as strings, rows sorted by (ID1, ID2), as h2est's IBD tables;
    * ``"none"``: as given.
    """
    pi, pj = ctx.positions(i), ctx.positions(j)
    if order == "none":
        return np.arange(pi.size), np.zeros(pi.size, dtype=bool)
    if order == "sample":
        swap = pi > pj
        a, b = np.where(swap, pj, pi), np.where(swap, pi, pj)
        return np.lexsort((b, a)), swap
    if order == "string":
        ii, jj = ctx.samples.iid[pi], ctx.samples.iid[pj]
        swap = ii > jj
        a, b = np.where(swap, jj, ii), np.where(swap, ii, jj)
        return np.lexsort((b, a)), swap
    raise ValueError(f"order must be 'sample', 'string' or 'none', got {order!r}")


def pair_columns(ctx, i, j, values: Mapping[str, np.ndarray] | None = None, *,
                 order: str = "sample", fid: bool = True,
                 names: tuple[str, ...] = ("FID1", "ID1", "FID2", "ID2")) -> dict[str, np.ndarray]:
    """Columns of a pairwise table: the two members' ids, then ``values``, in canonical order.

    ``values`` are symmetric per-pair columns (kinship, IBS0, ...), reordered with the rows.
    ``fid=False`` drops the FID columns (``names`` then gives the two id column names, or the
    last two of four). Withdrawn samples appear under their placeholders, as in the genotype
    files.
    """
    i = np.asarray(i, dtype=np.int64).reshape(-1)
    j = np.asarray(j, dtype=np.int64).reshape(-1)
    if i.shape != j.shape:
        raise ValueError("i and j must have the same length")
    rows, swap = pair_order(ctx, i, j, order)
    a, b = np.where(swap, j, i)[rows], np.where(swap, i, j)[rows]
    pa, pb = ctx.positions(a), ctx.positions(b)
    s = ctx.samples
    if fid:
        f1, i1, f2, i2 = names
        out = {f1: s.fid[pa], i1: s.iid[pa], f2: s.fid[pb], i2: s.iid[pb]}
    else:
        i1, i2 = names[-2:]
        out = {i1: s.iid[pa], i2: s.iid[pb]}
    for name, col in (values or {}).items():
        col = np.asarray(col)
        if col.shape[:1] != i.shape:
            raise ValueError(f"value column {name!r} needs one entry per pair ({i.size})")
        out[name] = col[rows]
    return out


def segment_columns(ctx, i, j, chrom, start_bp, end_bp,
                    values: Mapping[str, np.ndarray] | None = None, *, order: str = "sample",
                    fid: bool = True, chrom_name: str = "Chr",
                    snp_names: tuple[str, str, str] | None = ("StartSNP", "StopSNP", "N_SNP"),
                    names: tuple[str, ...] = ("FID1", "ID1", "FID2", "ID2")
                    ) -> dict[str, np.ndarray]:
    """Columns of a segment table: ids (as `pair_columns`), the chromosome label, ``values``
    (start/end positions, lengths, IBD type, ...) and, unless ``snp_names`` is None, the first
    and last exported variant inside each segment and their count (NA ids when none).

    ``chrom`` holds chromosome codes (map index + 1); ``start_bp``/``end_bp`` are only used for
    the variant columns; put them in ``values`` too, in the units the format wants.
    """
    chrom = np.asarray(chrom, dtype=np.int64).reshape(-1)
    start = np.asarray(start_bp, dtype=np.int64).reshape(-1)
    end = np.asarray(end_bp, dtype=np.int64).reshape(-1)
    from .variants import chrom_label

    style = ctx.layout.variants.chrom_style
    extra: dict[str, np.ndarray] = {chrom_name: np.array(
        [chrom_label(c, style) for c in chrom.tolist()], dtype=object)}
    if snp_names is not None:
        first, last, count = ctx.variants.span(chrom, start, end)
        vid = ctx.variants.id.astype(object)
        extra[snp_names[0]] = np.where(first >= 0, vid[np.maximum(first, 0)], None)
        extra[snp_names[1]] = np.where(last >= 0, vid[np.maximum(last, 0)], None)
        extra[snp_names[2]] = count
    extra.update(values or {})
    return pair_columns(ctx, np.asarray(i).reshape(-1), np.asarray(j).reshape(-1), extra,
                        order=order, fid=fid, names=names)
