"""Births per generation in England and Wales (D-0174): reproduces
``founders.histories.EW_BIRTHS_PER_GENERATION`` from the two cited series in this directory
(``SOURCES.md``). A generation is the births within 14.75 years of its mean year (interval 29.5
years, latest mean 1985, the UK profile's). Before 1838 births are the census population
(log-linear between censuses) times the crude birth rate of 1838-1850.

Run: ``python tail_shape.py``.
"""
import csv
import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))
B = {int(r["year"]): int(r["live_births"])
     for r in csv.DictReader(open(os.path.join(HERE, "ew_live_births_1838_2022.csv")))}
P = {int(r["year"]): int(r["population"])
     for r in csv.DictReader(open(os.path.join(HERE, "ew_census_population_1801_1911.csv")))}
YS = sorted(P)


def pop(y):
    for a, b in zip(YS, YS[1:]):
        if a <= y <= b:
            return P[a] * (P[b] / P[a]) ** ((y - a) / (b - a))
    a, b = YS[0], YS[1]
    return P[a] * (P[b] / P[a]) ** ((y - a) / (b - a))


def main(interval=29.5, latest=1985.0, n=8):
    cbr = sum(B[y] for y in range(1838, 1851)) / sum(pop(y) for y in range(1838, 1851))
    print(f"crude birth rate 1838-1850: {1000 * cbr:.1f} per 1000")
    out = []
    for k in range(n):
        c = latest - k * interval
        yrs = range(math.ceil(c - interval / 2), math.floor(c + interval / 2) + 1)
        tot = sum(B[y] if y in B else cbr * pop(y) for y in yrs) * (interval / len(yrs))
        est = sum(y not in B for y in yrs) / len(yrs)
        out.append((c, round(tot)))
        print(f"generation -{k}: mean year {c:.1f}, births {tot:,.0f}, "
              f"shape {tot / out[0][1]:.3f}, census-based share {est:.2f}")
    return out


if __name__ == "__main__":
    main()
