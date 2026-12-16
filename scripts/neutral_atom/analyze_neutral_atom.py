"""Rank correlations and comparisons for the neutral-atom model (Sec. IV.E and its appendix).

    python analyze_neutral_atom.py [--data ../../data/neutral_atom]

Reads neutral_atom_costs.csv and writes neutral_atom_rank.csv and neutral_atom_compare.csv.
Identical placements of a code (deterministic methods run with several seeds) are kept once.
Spearman correlations are computed within each code; the 95% intervals resample the distinct
placements of the code with replacement 2000 times. The pooled correlation is the Pearson
correlation of the within-code ranks, standardized within each code.
"""
import argparse
import os

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
ORDER = ["gt2", "gt15", "gt32", "rad2_3", "rad2_4", "rad3_3", "qtD4_3", "qtD6_3", "qtD8_3"]
LAB = {"gt2": "BB [[18,4,4]]", "gt15": "BB [[72,8,8]]", "gt32": "BB [[144,12,12]]",
       "rad2_3": "Radial [[24,2]]", "rad2_4": "Radial [[32,2]]", "rad3_3": "Radial [[54,8]]",
       "qtD4_3": "qTanner n=36", "qtD6_3": "qTanner n=54", "qtD8_3": "qTanner n=72"}


def pooled(df, x, y):
    z = lambda s: (s.rank() - (len(s) + 1) / 2) / np.sqrt((len(s) ** 2 - 1) / 12)
    return pearsonr(df.groupby("key")[x].transform(z), df.groupby("key")[y].transform(z))[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(HERE, "..", "..", "data", "neutral_atom"))
    args = ap.parse_args()
    R = pd.read_csv(os.path.join(args.data, "neutral_atom_costs.csv"))
    R = R.drop_duplicates(subset=["key", "method", "J", "A", "B"]).copy()
    rng = np.random.default_rng(0)

    rows = []
    for k in ORDER:
        g = R[R.key == k]
        d = {"code": LAB[k], "n": len(g)}
        for x in ["J", "UB", "F", "ParLB"]:
            for y in ["A", "B"]:
                d[f"{x}~{y}"] = spearmanr(g[x], g[y]).correlation
        for x in ["J", "UB"]:
            bs = []
            for _ in range(2000):
                s = g.iloc[rng.integers(0, len(g), len(g))]
                if s[x].nunique() > 1 and s.A.nunique() > 1:
                    bs.append(spearmanr(s[x], s.A).correlation)
            d[f"{x}~A_lo"], d[f"{x}~A_hi"] = np.percentile(bs, [2.5, 97.5])
        rows.append(d)
    C = pd.DataFrame(rows)
    print(C.round(2).to_string())
    print("pooled", {f"{x}~{y}": round(pooled(R, x, y), 3) for x in ["J", "UB", "F", "ParLB"] for y in ["A", "B"]})

    cmp = []
    for k in ORDER:
        g = R[R.key == k]
        o = g[g.method.str.startswith("ours")]
        h = g[g.method == "hal_default"]
        rnd = g[g.method == "random"]
        tor = g[g.method == "toric"]
        halall = g[g.method.str.startswith("hal")]
        cmp.append({
            "code": LAB[k],
            "A ours (spec/mds/spring mean)": "%.1f/%.1f/%.1f" % tuple(
                o[o.method == m].A.mean() for m in ["ours_spectral", "ours_mds", "ours_spring"]),
            "A HAL default": h.A.mean(), "A HAL best": halall.A.min(), "A random": rnd.A.mean(),
            "A toric": tor.A.mean() if len(tor) else np.nan, "A ours max": o.A.max(),
            "B ours mean": o.B.mean(), "B HAL default": h.B.mean(), "B random": rnd.B.mean(),
            "B toric": tor.B.mean() if len(tor) else np.nan})
    P = pd.DataFrame(cmp)
    print(P.round(1).to_string())
    C.to_csv(os.path.join(args.data, "neutral_atom_rank.csv"), index=False)
    P.to_csv(os.path.join(args.data, "neutral_atom_compare.csv"), index=False)


if __name__ == "__main__":
    main()
