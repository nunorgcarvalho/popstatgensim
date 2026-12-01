"""Figures as inline SVG, drawn from the ``figure`` data of a record. Colors come from CSS classes
of the page (so light and dark both read); sizes and numbers are formatted deterministically."""

from __future__ import annotations

import math
from html import escape
from typing import Any, Sequence

W, H = 360, 150
MAX_POINTS = 400            # a figure of more points than this is drawn with evenly spaced ones
PAD_L, PAD_R, PAD_T, PAD_B = 46, 10, 10, 26
SCATTER_PAD_L, SCATTER_PAD_B, SCATTER_TICKS = 58, 40, 5     # a scatter has two titled axes, five ticks each


def num(x: Any) -> float | None:
    """A finite float, or None (``"nan"``, ``None``, and non-numbers are not drawn)."""
    if isinstance(x, bool):
        return None
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def fmt(x: Any) -> str:
    """Short, deterministic text of a number (4 significant figures)."""
    if x is None:
        return "-"
    if isinstance(x, bool):
        return str(x).lower()
    if isinstance(x, int):
        return str(x)
    v = num(x)
    if v is None:
        return escape(str(x))
    if v == 0:
        return "0"
    return f"{v:.4g}"


def _p(v: float) -> str:
    return f"{v:.1f}"


def _seq(x: Any, n: int) -> list[Any]:
    if isinstance(x, (list, tuple)):
        out = list(x)
    else:
        out = [x] * n
    return (out + [None] * n)[:n]


def _svg(body: str, title: str) -> str:
    return (f'<svg class="fig" viewBox="0 0 {W} {H}" role="img" aria-label="{escape(title)}" '
            f'xmlns="http://www.w3.org/2000/svg">{body}</svg>')


def _verdict_class(v: Any) -> str:
    return "v-" + (v if isinstance(v, str) and v.isidentifier() else "none")


TICK_CHARS = 10                      # characters of an x tick label before it is cut


def _label_text(label: Any) -> str:
    """A tick label as plain text: a multi-part label (a list or tuple) joins its parts with ", "."""
    if isinstance(label, (list, tuple)):
        return ", ".join(str(x) for x in label)
    return str(label)


def _shorten(text: str, limit: int = TICK_CHARS) -> str:
    """Cut ``text`` to ``limit`` characters (the last an ellipsis). Cut the plain text, then escape it:
    cutting the escaped text can end inside an entity (``&#x27;`` -> ``&#``) and print it raw."""
    return text if len(text) <= limit else text[:limit - 1] + "\u2026"


def band_plot(labels: Sequence[Any], deviation: Any, se: Any, band: Any, z: Any, verdicts: Any,
              title: str = "deviation within its tolerance band") -> str:
    """Deviation per label as a point with a q-SE bar (q the interval's multiplier), over the tolerance band (shaded)."""
    n = max(len(labels), 1)
    labels = list(labels) if labels else [""]
    dev, ses, bnd, ver = (_seq(deviation, n), _seq(se, n), _seq(band, n), _seq(verdicts, n))
    zz = num(z) or 1.0
    top = 0.0
    for d, s, b in zip(dev, ses, bnd):
        d, s, b = num(d), num(s), num(b)
        top = max(top, abs(d) + zz * (s or 0) if d is not None else 0, b or 0)
    top = top * 1.15 or 1.0
    iw, ih = W - PAD_L - PAD_R, H - PAD_T - PAD_B
    slot = iw / n
    y = lambda v: PAD_T + ih / 2 - v / top * ih / 2
    out = [f'<line class="ax" x1="{PAD_L}" x2="{W - PAD_R}" y1="{_p(y(0))}" y2="{_p(y(0))}"/>',
           f'<line class="ax" x1="{PAD_L}" x2="{PAD_L}" y1="{PAD_T}" y2="{PAD_T + ih}"/>']
    for v in (top, 0.0, -top):
        out.append(f'<text class="tk" x="{PAD_L - 4}" y="{_p(y(v) + 3)}" text-anchor="end">{fmt(v)}</text>')
    step = max(1, math.ceil(n / 8))
    for i in range(n):
        cx = PAD_L + slot * (i + 0.5)
        b = num(bnd[i])
        if b is not None:
            out.append(f'<rect class="band" x="{_p(cx - slot / 2)}" y="{_p(y(b))}" width="{_p(slot)}" '
                       f'height="{_p(y(-b) - y(b))}"/>')
        d, s = num(dev[i]), num(ses[i])
        if d is not None:
            if s is not None:
                out.append(f'<line class="bar {_verdict_class(ver[i])}" x1="{_p(cx)}" x2="{_p(cx)}" '
                           f'y1="{_p(y(d - zz * s))}" y2="{_p(y(d + zz * s))}"/>')
            out.append(f'<circle class="pt {_verdict_class(ver[i])}" cx="{_p(cx)}" cy="{_p(y(d))}" r="3.2"/>')
        if i % step == 0:
            full = _label_text(labels[i] if i < len(labels) else "")
            out.append(f'<text class="tk" x="{_p(cx)}" y="{H - 10}" text-anchor="middle">'
                       f'<title>{escape(full)}</title>{escape(_shorten(full))}</text>')
    return _svg("".join(out), title)


def sweep_plot(data: dict, title: str = "deviation along the sweep") -> str:
    """One curve per target: deviation (with SE bar) against the driver or the swept value, the
    tolerance band, and the tripping point as a vertical dashed line."""
    targets = [t for t in (data.get("targets") or []) if isinstance(t, dict)]
    pts = [(num(p.get("x")), num(p.get("deviation")), num(p.get("se")), num(p.get("band")), p.get("verdict"))
           for t in targets for p in (t.get("points") or []) if isinstance(p, dict)]
    pts = [p for p in pts if p[0] is not None and p[1] is not None]
    if not pts:
        return ""
    xs = [p[0] for p in pts]
    logx = min(xs) > 0 and max(xs) / min(xs) >= 20
    fx = (lambda v: math.log10(v)) if logx else (lambda v: v)
    lo, hi = fx(min(xs)), fx(max(xs))
    span = (hi - lo) or 1.0
    iw, ih = W - PAD_L - PAD_R, H - PAD_T - PAD_B
    x = lambda v: PAD_L + (fx(v) - lo) / span * (iw - 12) + 6
    ymax = max(max(abs(p[1]) + (p[2] or 0) for p in pts), max((p[3] or 0) for p in pts)) * 1.15 or 1.0
    ymin = -ymax if any(p[1] < 0 for p in pts) else 0.0
    y = lambda v: PAD_T + ih - (v - ymin) / (ymax - ymin) * ih
    out = [f'<line class="ax" x1="{PAD_L}" x2="{W - PAD_R}" y1="{_p(y(max(ymin, 0.0)))}" y2="{_p(y(max(ymin, 0.0)))}"/>',
           f'<line class="ax" x1="{PAD_L}" x2="{PAD_L}" y1="{PAD_T}" y2="{PAD_T + ih}"/>']
    for v in (ymax, ymin):
        out.append(f'<text class="tk" x="{PAD_L - 4}" y="{_p(y(v) + 3)}" text-anchor="end">{fmt(v)}</text>')
    for tgt in targets:
        tp = sorted((p for p in (tgt.get("points") or []) if isinstance(p, dict)
                     and num(p.get("x")) is not None and num(p.get("deviation")) is not None),
                    key=lambda p: num(p["x"]))
        if not tp:
            continue
        bands = [(x(num(p["x"])), num(p.get("band"))) for p in tp if num(p.get("band")) is not None]
        if bands:
            upper = " ".join(f"{_p(a)},{_p(y(b))}" for a, b in bands)
            out.append(f'<polyline class="bandline" points="{upper}"/>')
            if ymin < 0:
                lower = " ".join(f"{_p(a)},{_p(y(-b))}" for a, b in bands)
                out.append(f'<polyline class="bandline" points="{lower}"/>')
        out.append('<polyline class="curve" points="' + " ".join(
            f"{_p(x(num(p['x'])))},{_p(y(num(p['deviation'])))}" for p in tp) + '"/>')
        for p in tp:
            cx, d, s = x(num(p["x"])), num(p["deviation"]), num(p.get("se"))
            if s is not None:
                out.append(f'<line class="bar {_verdict_class(p.get("verdict"))}" x1="{_p(cx)}" x2="{_p(cx)}" '
                           f'y1="{_p(y(d - s))}" y2="{_p(y(d + s))}"/>')
            out.append(f'<circle class="pt {_verdict_class(p.get("verdict"))}" cx="{_p(cx)}" cy="{_p(y(d))}" r="3.2"/>')
        trip = num(tgt.get("trips_at"))
        if trip is not None and (not logx or trip > 0):
            tx = min(max(x(trip), PAD_L), W - PAD_R)
            out.append(f'<line class="trip" x1="{_p(tx)}" x2="{_p(tx)}" y1="{PAD_T}" y2="{PAD_T + ih}"/>')
    ends = [min(xs), max(xs)]
    for v, anchor in zip(ends, ("start", "end")):
        out.append(f'<text class="tk" x="{_p(x(v))}" y="{H - 10}" text-anchor="{anchor}">{fmt(v)}</text>')
    axis = str(data.get("axis") or "")
    out.append(f'<text class="tk" x="{_p(PAD_L + iw / 2)}" y="{H - 10}" text-anchor="middle">'
               f'{escape(axis)}{" (log)" if logx else ""}</text>')
    return _svg("".join(out), title)


def scatter_plot(data: dict, slope: Any = None, title: str = "measured against predicted") -> str:
    """The measured value (left side, vertical, titled ``measured``) against the predicted one (right
    side, horizontal, titled ``predicted``), one point per label, with the line of equality (dashed) and the fitted line.
    ``slope`` is the fitted slope when the record states one; otherwise it is the least-squares
    slope of the points drawn from ``data``."""
    pairs = [(num(a), num(b)) for a, b in zip(data.get("rhs") or [], data.get("lhs") or [])]
    pairs = [(a, b) for a, b in pairs if a is not None and b is not None]
    if not pairs:
        return ""
    xs, ys = [a for a, _ in pairs], [b for _, b in pairs]
    lo, hi = min(xs + ys), max(xs + ys)
    pad = (hi - lo) * 0.06 or abs(hi) * 0.06 or 1.0
    lo, hi = lo - pad, hi + pad
    pl, pb = SCATTER_PAD_L, SCATTER_PAD_B           # room for the axis titles beside the tick labels
    iw, ih = W - pl - PAD_R, H - PAD_T - pb
    x = lambda v: pl + (v - lo) / (hi - lo) * iw
    y = lambda v: PAD_T + ih - (v - lo) / (hi - lo) * ih
    out = [f'<line class="ax" x1="{pl}" x2="{W - PAD_R}" y1="{PAD_T + ih}" y2="{PAD_T + ih}"/>',
           f'<line class="ax" x1="{pl}" x2="{pl}" y1="{PAD_T}" y2="{PAD_T + ih}"/>',
           f'<line class="ident" x1="{_p(x(lo))}" x2="{_p(x(hi))}" y1="{_p(y(lo))}" y2="{_p(y(hi))}"/>']
    first, last = lo + pad, hi - pad
    for i in range(SCATTER_TICKS):
        v = first + (last - first) * i / (SCATTER_TICKS - 1)
        out.append(f'<text class="tk" x="{pl - 4}" y="{_p(y(v) + 3)}" text-anchor="end">{fmt(v)}</text>')
        out.append(f'<text class="tk" x="{_p(x(v))}" y="{H - pb + 12}" text-anchor="middle">{fmt(v)}</text>')
    out.append(f'<text class="tk" x="{_p(pl + iw / 2)}" y="{H - 3}" text-anchor="middle">predicted</text>')
    out.append(f'<text class="tk" transform="rotate(-90)" x="{_p(-(PAD_T + ih / 2))}" y="9" '
               'text-anchor="middle">measured</text>')
    n = len(pairs)
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((a - mx) ** 2 for a in xs)
    b = num(slope)
    if b is None and sxx > 0:
        b = sum((a - mx) * (c - my) for a, c in pairs) / sxx
    if b is not None:
        a0 = my - b * mx
        ends = [(lo, a0 + b * lo), (hi, a0 + b * hi)]
        # clip the fitted line to the plot rectangle
        pts = []
        for px, py in ends:
            if py < lo or py > hi:
                py = min(max(py, lo), hi)
                px = (py - a0) / b if b else px
            pts.append((min(max(px, lo), hi), py))
        out.append(f'<line class="fit" x1="{_p(x(pts[0][0]))}" x2="{_p(x(pts[1][0]))}" '
                   f'y1="{_p(y(pts[0][1]))}" y2="{_p(y(pts[1][1]))}"/>')
    for a, c in pairs:
        out.append(f'<circle class="pt" cx="{_p(x(a))}" cy="{_p(y(c))}" r="1.6"/>')
    if b is not None:
        out.append(f'<text class="tk" x="{W - PAD_R}" y="{PAD_T + 8}" text-anchor="end">slope {fmt(b)}</text>')
    return _svg("".join(out), title)


def fitted_slope(rec: dict) -> Any:
    """The slope a regression record states, from the row of its table named ``slope``, or None."""
    for row in rec.get("table") or []:
        if isinstance(row, dict) and row.get("coefficient") == "slope" and num(row.get("value")) is not None:
            return row["value"]
    return None


def thin(data: dict, cap: int | None) -> tuple[dict, int, int]:
    """``(data, shown, total)``: every list of ``data`` that is as long as its ``labels`` cut to at
    most ``cap`` evenly spaced entries (the same ones in each list). Without ``cap``, or when the
    figure is short enough, ``data`` is returned as it is."""
    labels = data.get("labels")
    total = len(labels) if isinstance(labels, list) else 0
    if not cap or total <= cap:
        return data, total, total
    keep = sorted({round(i * (total - 1) / (cap - 1)) for i in range(cap)}) if cap > 1 else [0]
    cut = {k: ([v[i] for i in keep] if isinstance(v, list) and len(v) == total else v)
           for k, v in data.items()}
    return cut, len(keep), total


def _mult(data: dict) -> Any:
    """The multiplier of a drawn SE bar: the Student quantile when the record has one, else z."""
    return data.get("quantile") if data.get("quantile") is not None else data.get("confidence_z")


def figure_svg(fig: Any, slope: Any = None, max_points: int | None = None) -> str:
    """The SVG of a record's ``figure``, or an empty string when it holds nothing drawable (an
    unknown kind, missing data): a report shows what it can and never fails on the rest.
    ``slope`` is the fitted slope of a scatter, when the record states one; ``max_points`` limits
    the points of a scatter, series or forest to that many evenly spaced ones."""
    if not isinstance(fig, dict) or not isinstance(fig.get("data"), dict):
        return ""
    data, kind = fig["data"], fig.get("kind")
    try:
        if kind in ("scatter", "series", "forest"):
            data = thin(data, max_points)[0]
        if kind == "scatter":
            return scatter_plot(data, slope)
        if kind == "sweep":
            return sweep_plot(data)
        if kind == "interval":
            return band_plot([""], data.get("deviation"), data.get("se"), data.get("band"),
                             _mult(data), None, "deviation within its tolerance band"
                             if data.get("band") is not None else "deviation (a sign or inequality: no band)")
        if kind in ("series", "forest") and "deviation" in data:
            labels = data.get("labels") or []
            return band_plot(labels, data.get("deviation"), data.get("se"), data.get("band"),
                             _mult(data), data.get("verdict"))
    except (TypeError, ValueError, ZeroDivisionError):
        return ""
    return ""
