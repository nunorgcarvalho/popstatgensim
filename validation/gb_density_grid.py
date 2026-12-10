"""Build the population grid of Great Britain shipped with popstatgensim (`population.britain`).

Source: GHS-POP R2023A, epoch 1975, 1 km grid in World Mollweide (ESRI:54009), from the European
Commission's Joint Research Centre Global Human Settlement Layer (Schiavina, Freire, Carioli and
MacManus 2023, "GHS-POP R2023A - GHS population grid multitemporal (1975-2030)", European
Commission, Joint Research Centre, doi:10.2905/2FF68A52-5B5B-4A22-8F40-C41DA8332CFE). Licence:
CC BY 4.0 ((c) European Union, 1995-2026; reuse allowed with credit, changes indicated). Tiles
``GHS_POP_E1975_GLOBE_R2023A_54009_1000_V1_0_R{2,3,4}_C{18,19}`` (and R2_C17) from
https://jeodpp.jrc.ec.europa.eu/ftp/jrc-opendata/GHSL/GHS_POP_GLOBE_R2023A/
GHS_POP_E1975_GLOBE_R2023A_54009_1000/V1-0/tiles/.

Changes made (the derived grid): each 1 km pixel's center is taken from Mollweide to WGS84
latitude and longitude (inverse Mollweide on the sphere of radius 6,378,137 m), then to the
British National Grid (Helmert transformation to OSGB36, Transverse Mercator on the Airy 1830
ellipsoid; accurate to a few meters, far below the cell size), and its population is added to
the square cell of side ``--cell`` km (default 20) of the National Grid that contains it, from
the grid's origin. Pixels outside Great Britain (Ireland, Northern Ireland, the Isle of Man, the
Channel Islands, France and the Low Countries) are dropped by a coarse latitude-longitude mask
(`gb_mask`). Only cells with people are written (``ix``, ``iy``: the cell's index from the grid's origin;
``population``: rounded to whole people), as a ``.npz``; ``population.maps`` records the content's
sha256.

Needs ``tifffile`` (and ``imagecodecs`` for the tiles' compression), which the package does not
depend on. Read the downloaded tiles as untrusted data (``python -I``)::

    python -I validation/gb_density_grid.py --tiles <dir with the .tif tiles> \
        --out src/popstatgensim/population/data/gb_1975_20km.npz
"""

from __future__ import annotations

import argparse
import glob
import os
import sys

import numpy as np

R_MOLLWEIDE = 6_378_137.0


def inverse_mollweide(x, y, R=R_MOLLWEIDE):
    """(lat, lon) in degrees of Mollweide coordinates (meters, central meridian 0)."""
    theta = np.arcsin(np.clip(y / (np.sqrt(2.0) * R), -1.0, 1.0))
    lat = np.arcsin(np.clip((2 * theta + np.sin(2 * theta)) / np.pi, -1.0, 1.0))
    lon = np.pi * x / (2 * np.sqrt(2.0) * R * np.cos(theta))
    return np.degrees(lat), np.degrees(lon)


def wgs84_to_bng(lat, lon):
    """British National Grid (easting, northing) in meters of WGS84 latitude and longitude
    (degrees): Helmert to OSGB36, then the National Grid's Transverse Mercator (Ordnance Survey,
    "A guide to coordinate systems in Great Britain")."""
    phi, lam = np.radians(lat), np.radians(lon)
    # WGS84 geodetic -> cartesian
    a, b = 6_378_137.0, 6_356_752.3141
    e2 = 1 - b * b / (a * a)
    nu = a / np.sqrt(1 - e2 * np.sin(phi) ** 2)
    X = nu * np.cos(phi) * np.cos(lam)
    Y = nu * np.cos(phi) * np.sin(lam)
    Z = (1 - e2) * nu * np.sin(phi)
    # Helmert WGS84 -> OSGB36
    tx, ty, tz = -446.448, 125.157, -542.060
    s = 20.4894e-6
    rx, ry, rz = (np.radians(v / 3600) for v in (-0.1502, -0.2470, -0.8421))
    X2 = tx + (1 + s) * X - rz * Y + ry * Z
    Y2 = ty + rz * X + (1 + s) * Y - rx * Z
    Z2 = tz - ry * X + rx * Y + (1 + s) * Z
    # cartesian -> Airy 1830 geodetic
    a, b = 6_377_563.396, 6_356_256.909
    e2 = 1 - b * b / (a * a)
    p = np.sqrt(X2 ** 2 + Y2 ** 2)
    phi = np.arctan2(Z2, p * (1 - e2))
    for _ in range(10):
        nu = a / np.sqrt(1 - e2 * np.sin(phi) ** 2)
        phi = np.arctan2(Z2 + e2 * nu * np.sin(phi), p)
    lam = np.arctan2(Y2, X2)
    # Transverse Mercator (National Grid)
    F0, phi0, lam0, N0, E0 = 0.9996012717, np.radians(49.0), np.radians(-2.0), -100_000.0, 400_000.0
    n = (a - b) / (a + b)
    sp, cp = np.sin(phi), np.cos(phi)
    nu = a * F0 / np.sqrt(1 - e2 * sp ** 2)
    rho = a * F0 * (1 - e2) / (1 - e2 * sp ** 2) ** 1.5
    eta2 = nu / rho - 1
    dp, sp_ = phi - phi0, phi + phi0
    M = b * F0 * ((1 + n + 1.25 * n ** 2 + 1.25 * n ** 3) * dp
                  - (3 * n + 3 * n ** 2 + 21 / 8 * n ** 3) * np.sin(dp) * np.cos(sp_)
                  + (15 / 8 * n ** 2 + 15 / 8 * n ** 3) * np.sin(2 * dp) * np.cos(2 * sp_)
                  - 35 / 24 * n ** 3 * np.sin(3 * dp) * np.cos(3 * sp_))
    tp = np.tan(phi)
    I = M + N0
    II = nu / 2 * sp * cp
    III = nu / 24 * sp * cp ** 3 * (5 - tp ** 2 + 9 * eta2)
    IIIA = nu / 720 * sp * cp ** 5 * (61 - 58 * tp ** 2 + tp ** 4)
    IV = nu * cp
    V = nu / 6 * cp ** 3 * (nu / rho - tp ** 2)
    VI = nu / 120 * cp ** 5 * (5 - 18 * tp ** 2 + tp ** 4 + 14 * eta2 - 58 * tp ** 2 * eta2)
    dl = lam - lam0
    N = I + II * dl ** 2 + III * dl ** 4 + IIIA * dl ** 6
    E = E0 + IV * dl + V * dl ** 3 + VI * dl ** 5
    return E, N


# Western edge of Great Britain against Ireland and Northern Ireland: (latitude, longitude)
# vertices; land west of this line between 51.3 and 55.5 N is Irish. It passes between Kintyre
# and Antrim, the Rhins of Galloway and the Ards peninsula, Anglesey and Lleyn and Dublin, and
# Pembrokeshire and Wexford.
_IRISH_SEA_LINE = np.array([(55.50, -6.05), (54.75, -5.35), (54.50, -5.25), (53.00, -5.60),
                            (52.00, -5.75), (51.40, -6.00), (51.30, -7.00)])


def gb_mask(lat, lon):
    """True where a point is in Great Britain (with its islands; Scilly, the Hebrides, Orkney and
    Shetland included), False in Ireland, Northern Ireland, the Isle of Man, the Channel Islands,
    France and the Low Countries. Coarse: right for land, at 1 km."""
    lat, lon = np.asarray(lat), np.asarray(lon)
    ok = (lat > 49.85) & (lat < 61.0) & (lon > -9.0) & (lon < 1.8)
    ok &= ~((lat < 51.1) & (lon > 1.4))                                  # France (Calais)
    ok &= ~((lat < 50.5) & (lon > -1.0))                                 # France (Normandy)
    band = (lat > 51.3) & (lat < 55.5)
    pts = _IRISH_SEA_LINE[::-1]                                            # increasing latitude
    edge = np.interp(lat, pts[:, 0], pts[:, 1])
    ok &= ~(band & (lon < edge))                                           # Ireland
    ok &= ~((lat > 54.03) & (lat < 54.43) & (lon > -4.85) & (lon < -4.30))  # Isle of Man
    return ok


def read_tile(path):
    sys.path.append(os.environ.get("PSG_TIFF_LIB", ""))
    import tifffile

    with tifffile.TiffFile(path) as tf:
        pg = tf.pages[0]
        a = pg.asarray().astype(np.float64)
        sx, sy = pg.tags[33550].value[:2]
        x0, y0 = pg.tags[33922].value[3:5]
    a[~np.isfinite(a) | (a < 0)] = 0.0
    ny, nx = a.shape
    x = x0 + sx * (np.arange(nx) + 0.5)
    y = y0 - sy * (np.arange(ny) + 0.5)
    return a, x, y


def build(tiles, cell_km):
    cell = cell_km * 1000.0
    acc: dict[tuple[int, int], float] = {}
    tot_gb = tot_all = 0.0
    for p in sorted(tiles):
        a, x, y = read_tile(p)
        r, c = np.nonzero(a > 0)
        if r.size == 0:
            continue
        lat, lon = inverse_mollweide(x[c], y[r])
        pop = a[r, c]
        near = (lat > 49.0) & (lat < 62.0) & (lon > -11.0) & (lon < 3.0)
        lat, lon, pop = lat[near], lon[near], pop[near]
        tot_all += pop.sum()
        keep = gb_mask(lat, lon)
        E, N = wgs84_to_bng(lat[keep], lon[keep])
        ix, iy = np.floor(E / cell).astype(int), np.floor(N / cell).astype(int)
        for i, j, v in zip(ix, iy, pop[keep]):
            acc[(i, j)] = acc.get((i, j), 0.0) + v
        tot_gb += pop[keep].sum()
    print(f"population near the British Isles {tot_all:,.0f}; Great Britain {tot_gb:,.0f}; "
          f"cells {len(acc)}", file=sys.stderr)
    return acc


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tiles", required=True, help="directory searched for GHS-POP .tif tiles")
    ap.add_argument("--cell", type=float, default=20.0, help="cell side in km")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    tiles = glob.glob(os.path.join(a.tiles, "**", "*.tif"), recursive=True)
    acc = build(tiles, a.cell)
    keys = [k for k in sorted(acc, key=lambda k: (k[1], k[0])) if round(acc[k]) > 0]
    ix = np.array([k[0] for k in keys], dtype=np.int16)
    iy = np.array([k[1] for k in keys], dtype=np.int16)
    pop = np.array([int(round(acc[k])) for k in keys], dtype=np.int64)
    np.savez(a.out, ix=ix, iy=iy, population=pop, cell=np.float64(a.cell),
             origin=np.zeros(2))
    from hashlib import sha256
    h = sha256(ix.astype("<i8").tobytes() + iy.astype("<i8").tobytes()
               + pop.astype("<i8").tobytes()).hexdigest()
    print(f"cells {pop.size}, people {pop.sum():,}, content sha256 {h}", file=sys.stderr)

if __name__ == "__main__":
    main()
