"""Rank test of the geometric cost against HAL's hardware complexity (Sec. IV.D and Appendix).

    python rank_test_analysis.py [--data ../../data/hal_comparison]

Reads rank_test_per_run.csv (from rank_test_scores.py) and writes
- rank_test_summary.csv: within-code Spearman correlation of J with C_hw, with a 95% bootstrap
  interval (2000 resamples of the placements of the code, percentiles 2.5 and 97.5), and where the
  placement with the lowest J ranks in C_hw;
- termwise_by_code.csv: within-code correlations of each term of J with C_hw (with bootstrap
  intervals) and between the terms;
- weight_sweep.csv: pooled and per-code correlations for J_w = F + a UB + b ParLB.
The pooled correlation is the Pearson correlation of the within-code ranks, standardized within
each code.
"""
import argparse
import os

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
ORDER_KEYS = ["gt2", "gt15", "gt32", "rad2_3", "rad2_4", "rad3_3", "qtD4_3", "qtD6_3", "qtD8_3"]


def pooled(df, col):
    def z(s):
        r = s.rank()
        n = len(s)
        return (r - (n + 1) / 2) / np.sqrt((n ** 2 - 1) / 12)
    a = df.groupby("code")[col].transform(z)
    b = df.groupby("code")["C_hw"].transform(z)
    return pearsonr(a, b)[0]


def summary(sc):
    rng = np.random.default_rng(0)

    def boot_ci(x, y, B=2000):
        n = len(x)
        vals = []
        for _ in range(B):
            i = rng.integers(0, n, n)
            if len(set(x[i])) > 1 and len(set(y[i])) > 1:
                vals.append(spearmanr(x[i], y[i]).statistic)
        return np.percentile(vals, [2.5, 97.5])

    rows = []
    for k in ORDER_KEYS:
        d = sc[sc.key == k]
        x, y = d.J.values, d.C_hw.values
        rho, p = spearmanr(x, y)
        lo, hi = boot_ci(x, y)
        best_J = d.loc[d.J.idxmin()]
        rows.append(dict(key=k, code=d.code.iloc[0], n=len(d), rho_J=rho, ci_lo=lo, ci_hi=hi, p=p,
                         rho_meanlen=spearmanr(d.mean_len, y).statistic,
                         rho_F=spearmanr(d.F, y).statistic, rho_ParLB=spearmanr(d.ParLB, y).statistic,
                         bestJ_method=best_J.method, bestJ_Chw=best_J.C_hw, min_Chw=d.C_hw.min(),
                         bestJ_rank_in_Chw=int((d.C_hw < best_J.C_hw).sum()) + 1))
    return pd.DataFrame(rows)


def termwise(df):
    order = [df[df.key == k].code.iloc[0] for k in ORDER_KEYS]
    rng = np.random.default_rng(0)
    rows = []
    for c in order:
        g = df[df.code == c].reset_index(drop=True)
        n = len(g)
        d = {"code": c, "n": n}
        for col in ["J", "F", "UB", "ParLB"]:
            d[col] = spearmanr(g[col], g.C_hw).correlation
        d["F~UB"] = spearmanr(g.F, g.UB).correlation
        d["F~Par"] = spearmanr(g.F, g.ParLB).correlation
        d["UB~Par"] = spearmanr(g.UB, g.ParLB).correlation
        for col in ["F", "UB", "ParLB"]:
            bs = []
            for _ in range(2000):
                s = g.iloc[rng.integers(0, n, n)]
                if s[col].nunique() < 2 or s.C_hw.nunique() < 2:
                    continue
                bs.append(spearmanr(s[col], s.C_hw).correlation)
            d[col + "_lo"], d[col + "_hi"] = np.nanpercentile(bs, [2.5, 97.5])
        rows.append(d)
    return pd.DataFrame(rows)


def weight_sweep(df):
    df = df.copy()
    out = []
    for a in [0, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 1.0]:
        for b in [0, 0.25, 0.5, 1, 2]:
            df["Jw"] = df.F + a * df.UB + b * df.ParLB
            per = [spearmanr(g.Jw, g.C_hw).correlation for _, g in df.groupby("code")]
            out.append({"a": a, "b": b, "pooled": pooled(df, "Jw"), "min": min(per), "max": max(per)})
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(HERE, "..", "..", "data", "hal_comparison"))
    args = ap.parse_args()
    df = pd.read_csv(os.path.join(args.data, "rank_test_per_run.csv"))
    S = summary(df)
    T = termwise(df)
    W = weight_sweep(df)
    print(S[["code", "n", "rho_J", "ci_lo", "ci_hi", "bestJ_rank_in_Chw"]].round(2).to_string(index=False))
    print("pooled", {c: round(pooled(df, c), 3) for c in ["J", "F", "UB", "ParLB"]})
    S.to_csv(os.path.join(args.data, "rank_test_summary.csv"), index=False)
    T.to_csv(os.path.join(args.data, "termwise_by_code.csv"), index=False)
    W.to_csv(os.path.join(args.data, "weight_sweep.csv"), index=False)


if __name__ == "__main__":
    main()
