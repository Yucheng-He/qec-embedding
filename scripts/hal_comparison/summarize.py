"""Summarize the HAL runs into the numbers of Sec. IV.D and Appendix H.

Input: data/hal_comparison/hal_runs.csv (one row per HAL run).
Methods: hal_default, hal_toric, hal_lay_<layout> (HAL alone);
b1_<emb> (our placement passed to HAL); b1s_<emb>_<c> (our placement at s = c*sqrt(|V_T|));
b2_<emb> (hybrid: HAL tiering, our placement of the planar subgraph).
"""
import argparse
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

CODES = ["gt2", "gt15", "gt32", "rad2_3", "rad2_4", "rad3_3", "qtD4_3", "qtD6_3", "qtD8_3"]
EMBS = ["spectral", "mds", "spring"]


def load(path):
    df = pd.read_csv(path)
    df = df[df.ok.astype(str) == "True"].copy()
    for c in ["num_tiers", "avg_coupler_length", "avg_tsvs_per_edge", "hardware_complexity"]:
        df[c] = pd.to_numeric(df[c])
    df["hc"] = df.hardware_complexity
    return df


def main_table(df):
    rows = []
    for k in CODES:
        d = df[df.key == k]
        hal = d[d.method == "hal_default"]
        hal_all = pd.concat([hal.hc, d[d.method.str.startswith("hal_lay_")].hc, d[d.method == "hal_toric"].hc])
        r = dict(key=k, hal_mean=hal.hc.mean(), hal_best=hal.hc.min(), hal_all_best=hal_all.min(),
                 cl_hal=hal.avg_coupler_length.mean())
        for e in EMBS:
            o = d[d.method == f"b1_{e}"]
            r[f"{e}_mean"] = o.hc.mean()
            r[f"{e}_best"] = o.hc.min()
            r[f"{e}_n"] = len(o)
            r[f"{e}_red_pct"] = 100 * (1 - (o.hc.mean() - 1) / (r["hal_mean"] - 1))
            r[f"{e}_cl"] = o.avg_coupler_length.mean()
            r[f"{e}_tiers"] = o.num_tiers.mean()
            r[f"{e}_tsv"] = o.avg_tsvs_per_edge.mean()
            b2 = d[d.method == f"b2_{e}"]
            r[f"hybrid_{e}_mean"] = b2.hc.mean()
        r["spring_best_vs_hal_all_red_pct"] = 100 * (1 - (r["spring_best"] - 1) / (r["hal_all_best"] - 1))
        sp = d[d.method == "b1_spring"].hc
        r["mannwhitney_p"] = mannwhitneyu(sp, hal.hc, alternative="less").pvalue
        r["tiers_hal"] = hal.num_tiers.mean()
        r["tsv_hal"] = hal.avg_tsvs_per_edge.mean()
        rows.append(r)
    return pd.DataFrame(rows)


def sensitivity(df):
    rows = []
    for k in CODES:
        d = df[df.key == k]
        for e in EMBS:
            row = dict(key=k, embedding=e)
            for c in [0.35, 0.5, 0.7]:
                m = f"b1_{e}" if c == 0.5 else f"b1s_{e}_{c}"
                x = d[(d.method == m) & (d.seed == 0)].hc
                row[f"c={c}"] = x.mean() if len(x) else np.nan
            row["hal_mean"] = d[d.method == "hal_default"].hc.mean()
            rows.append(row)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="data/hal_comparison/hal_runs.csv")
    ap.add_argument("--outdir", default="data/hal_comparison")
    args = ap.parse_args()
    df = load(args.runs)
    T = main_table(df)
    S = sensitivity(df)
    T.to_csv(f"{args.outdir}/summary.csv", index=False)
    S.to_csv(f"{args.outdir}/sensitivity.csv", index=False)
    pd.set_option("display.width", 250)
    print(T[["key", "hal_mean", "hal_best", "spectral_mean", "mds_mean", "spring_mean", "spring_best",
             "spectral_red_pct", "mds_red_pct", "spring_red_pct", "spring_best_vs_hal_all_red_pct",
             "mannwhitney_p"]].round(4).to_string(index=False))
    print(S.round(3).to_string(index=False))
