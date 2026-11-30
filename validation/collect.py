"""Concatenate the per-script result tables of a validation run into one markdown file.

    python validation/collect.py RESULTS_DIR [OUT.md]
"""

import json
import os
import sys

ORDER = ["am_equilibrium", "relative_covariances", "spouse_covariance", "vertical_transmission",
         "greml_bias", "ldsc", "prscs"]


def main():
    res = sys.argv[1]
    out = sys.argv[2] if len(sys.argv) > 2 else os.path.join(res, "ALL.md")
    parts, summary = [], []
    for name in ORDER:
        md, js = os.path.join(res, f"{name}.md"), os.path.join(res, f"{name}.json")
        if not os.path.exists(md):
            summary.append(f"| {name} | missing | | |")
            continue
        parts.append(open(md).read())
        d = json.load(open(js))
        failed = [c["name"] for c in d["checks"] if c["status"] in ("DISAGREES", "FAIL", "BIAS NOT SEEN")]
        summary.append(f"| {name} | {len(d['checks'])} checks | {len(failed)} failed | "
                       f"{d['elapsed_s']:.0f} s |")
    text = ("| script | checks | failed | time |\n|---|---|---|---|\n" + "\n".join(summary)
            + "\n\n" + "\n\n".join(parts))
    open(out, "w").write(text)
    print(text)


if __name__ == "__main__":
    main()
