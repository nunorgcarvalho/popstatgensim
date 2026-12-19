"""Figure of the family-size curves (PROVISIONAL): the family-size shares of the free parity
factors and the two curves at constant size (`spacing_factor` fits age, drop, rise_fall), and of
the 1955 generation's own drop curve against ONS (`curve_1955`). Reads the run outputs in scratch
(post-merge run v6_merged; the rise-and-fall fit from the pre-merge run v5_spacing_age).

    python plot_parity_curves.py <output .png>
"""
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

V6 = "/n/scratch/users/n/nur479/mating_fit_uk/v6_merged"
V5 = "/n/scratch/users/n/nur479/mating_fit_uk/v5_spacing_age"
out = sys.argv[1]
GRAY, C = "#9a9a9a", ["#257de0", "#f47230", "#00b894"]
labels = ["0", "1", "2", "3", "4+"]


def shares(summary):
    s = [summary[k][0] for k in ("childless", "share_1", "share_2", "share_3")]
    return s + [summary["share_4"][0] + summary["share_5p"][0]]


def sds(summary):
    return [summary[k][1] for k in ("childless", "share_1", "share_2", "share_3", "share_4")]


v6, v5 = json.load(open(f"{V6}/spacing_factor_verify.json")), json.load(open(f"{V5}/spacing_factor_verify.json"))
rec = json.load(open(f"{V6}/spacing_factor_age.json"))
tg = {t["id"]: t["target"] for t in rec["targets"]}
target = [tg[k] for k in ("childless", "one_offspring", "two_offspring", "three_offspring", "four_plus_offspring")]
series = [("free factors (age)", v6["age"]["summary"]), ("drop curve", v6["drop"]["summary"]),
          ("rise-and-fall curve (pre-merge)", v5["rise_fall"]["summary"])]

c55 = json.load(open(f"{V6}/curve_drop/curve_1955.json"))
fits = c55["fits"]
best = min((k for k in fits if k != "rule_only" and fits[k]["shape"] != "parity"), key=lambda k: fits[k]["cost"])
free = [k for k in fits if fits[k]["shape"] == "parity"]
best_free = min(free, key=lambda k: fits[k]["cost"]) if free else None


def gen7(fit):
    rows = [c55["verify"][fit][s]["7"] for s in c55["verify"][fit]]
    sh = np.array([r["shares"] for r in rows])
    return sh.mean(0), sh.std(0, ddof=1), rows[0]["ons_shares"]


fig, ax = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
x = np.arange(5)
w = 0.2
ax[0].bar(x - 1.5 * w, target, w * 0.9, color=GRAY, label="target (uk_1900_1940)")
for i, (name, s) in enumerate(series):
    ax[0].bar(x + (i - 0.5) * w, shares(s), w * 0.9, color=C[i], label=name)
ax[0].set_title("Constant size: family-size shares (verify seeds 101-103)", fontsize=10)
r_m, r_s, ons = gen7("rule_only")
b_m, b_s, _ = gen7(best)
w2 = 0.2
ax[1].bar(x - 1.5 * w2, ons, w2 * 0.9, color=GRAY, label="ONS, women born 1955")
ax[1].bar(x - 0.5 * w2, r_m, w2 * 0.9, yerr=r_s, color=C[0], label="baseline drop curve, ever-mating rule only")
ax[1].bar(x + 0.5 * w2, b_m, w2 * 0.9, yerr=b_s, color=C[1], label="own drop curve, best fit (a step: sharpness at its limit)")
if best_free:
    f_m, f_s, _ = gen7(best_free)
    ax[1].bar(x + 1.5 * w2, f_m, w2 * 0.9, yerr=f_s, color=C[2], label="own free table, best fit")
ax[1].set_title("UK run, generation born about 1955 (seeds 1-3)", fontsize=10)
for a in ax:
    a.set_xticks(x, labels)
    a.set_xlabel("number of offspring")
    a.grid(axis="y", color="#e5e5e5", lw=0.8)
    a.set_axisbelow(True)
    for s in ("top", "right"):
        a.spines[s].set_visible(False)
ax[0].legend(fontsize=8, frameon=False, loc="upper right")
ax[1].legend(fontsize=8, frameon=False, loc="upper left")
ax[0].set_ylabel("share of women")
ax[0].set_ylim(0, 0.56)
fig.tight_layout()
fig.savefig(out, dpi=150)
print(out, best, best_free)
