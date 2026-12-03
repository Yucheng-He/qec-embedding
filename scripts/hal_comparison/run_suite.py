"""Run HAL experiments and append one row per run to a CSV file.

Usage: python run_suite.py OUT.csv KEY:METHOD:SEED [KEY:METHOD:SEED ...]

METHOD is one of
  hal_default, hal_toric, hal_lay_<kamada_kawai|spectral|spring>,
  b1_<spectral|mds|spring>          our placement at s = 0.5 sqrt(|V_T|),
  b1s_<spectral|mds|spring>_<c>     our placement at s = c sqrt(|V_T|),
  b2_<spectral|mds|spring>          hybrid variant.
The paper used seeds 0-9 for gt2, rad2_3, rad2_4, qtD4_3, qtD6_3; 0-5 for rad3_3, qtD8_3, gt15; 0-2 for gt32.
"""
import os
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd


def job(task):
    key, method, seed = task
    from hal_codes import get_code
    from harness import run_hal, run_hal_hybrid, our_positions
    name, G, toric_pos = get_code(key)
    if method == "hal_default":
        r = run_hal(G, key, seed=seed)
    elif method == "hal_toric":
        r = run_hal(G, key, custom_pos=toric_pos, toric=True, seed=seed)
    elif method.startswith("hal_lay_"):
        r = run_hal(G, key, layout=method[len("hal_lay_"):], seed=seed)
    elif method.startswith("b1s_"):
        _, emb, c = method.split("_")
        pos = our_positions(G, layout=emb, scale=float(c) * np.sqrt(G.number_of_nodes()), seed=42 + seed)
        r = run_hal(G, key, custom_pos=pos, seed=seed)
    elif method.startswith("b1_"):
        r = run_hal(G, key, custom_pos=our_positions(G, layout=method[3:], seed=42 + seed), seed=seed)
    elif method.startswith("b2_"):
        r = run_hal_hybrid(G, key, layout=method[3:], seed=seed)
    else:
        raise ValueError(method)
    r.update(code=name, key=key, method=method, seed=seed)
    return r


if __name__ == "__main__":
    out = sys.argv[1]
    tasks = []
    for spec in sys.argv[2:]:
        k, m, s = spec.split(":")
        tasks.append((k, m, int(s)))
    with Pool(2, maxtasksperchild=1) as pool:
        for r in pool.imap_unordered(job, tasks):
            pd.DataFrame([r]).to_csv(out, mode="a", header=not os.path.exists(out), index=False)
            print(r["key"], r["method"], r["seed"], round(r.get("hardware_complexity", -1), 3), flush=True)
