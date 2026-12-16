"""Geometric cost J of the first-tier placement of every HAL run (rank test, Sec. IV.D).

    python rank_test_scores.py [--runs ../../data/hal_comparison/hal_runs.csv]
                               [--out ../../data/hal_comparison/rank_test_per_run.csv]

For every successful run in hal_runs.csv, the first-tier placement is regenerated with the same
method and seed (HAL's placement step only, without routing), and J = F + 0.02 UB + 0.5 ParLB is
evaluated with shortest-path routing on the rectilinear lattice. Runs that give the same placement
and the same C_hw are kept once. The output is the input of rank_test_analysis.py.
"""
import argparse
import contextlib
import io
import os
import random
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import hal.hal as halmod  # noqa: E402
from hal.hal import HardwareAwareLayout  # noqa: E402
from hal.settings import Settings  # noqa: E402

import hal_codes  # noqa: E402
from harness import our_positions, _our_planar_layout  # noqa: E402
from qec_embedding.pipeline2d import (shortest_path_routes_2d, compute_swap_metrics_2d,  # noqa: E402
                                      compute_footprint_metrics_2d)

W_F, W_UB, W_PAR = 1.0, 0.02, 0.5
DATA = os.path.join(HERE, "..", "..", "data", "hal_comparison")

_ORIG_RAST = halmod.placing.rasterise
_ORIG_SYS = halmod.placing.get_systematic_unique_layout
_cap = {}


def _rast(pos, *a, **k):
    out = _ORIG_RAST(pos, *a, **k)
    _cap["pos"] = {n: tuple(v) for n, v in out.items()}
    return out


def placement(key, method, seed):
    """First-tier placement of one run, regenerated with the run's method and seed."""
    name, G, toric = hal_codes.get_code(key)
    if method.startswith("b1s_"):
        _, emb, c = method.split("_")
        return G, our_positions(G, layout=emb, scale=float(c) * np.sqrt(G.number_of_nodes()), seed=42 + seed)
    if method.startswith("b1_"):
        return G, our_positions(G, layout=method[3:], seed=42 + seed)
    if method == "hal_toric":
        return G, {n: tuple(v) for n, v in toric.items()}
    layout = method[len("hal_lay_"):] if method.startswith("hal_lay_") else None
    if method.startswith("b2_"):
        halmod.placing.get_systematic_unique_layout = _our_planar_layout(layout=method[3:], seed=42 + seed)
    halmod.placing.rasterise = _rast
    try:
        random.seed(seed)
        np.random.seed(seed)
        st = Settings(verbose=False)
        if layout:
            st.layout = layout
        _cap.clear()
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            h = HardwareAwareLayout(name=key, directory_path="/tmp/haldb_rank", tanner_graph=G, settings=st)
            h.place()
        return G, dict(_cap["pos"])
    finally:
        halmod.placing.get_systematic_unique_layout = _ORIG_SYS
        halmod.placing.rasterise = _ORIG_RAST


def geometric_score(G, pos):
    pins = {n: (int(round(p[0])), int(round(p[1]))) for n, p in pos.items()}
    assert set(pins) == set(G.nodes()), "placement misses nodes"
    nonint = max(abs(p[0] - round(p[0])) + abs(p[1] - round(p[1])) for p in pos.values())
    routes = shortest_path_routes_2d(pins, G.edges(), geometry="rect")
    m = compute_swap_metrics_2d(pins, routes, geometry="rect")
    fp = compute_footprint_metrics_2d(pins, routes)
    J = W_F * fp["Sites"] + W_UB * m["UB"] + W_PAR * m["DepthLB"]
    return dict(J=J, F=fp["Sites"], UB=m["UB"], ParLB=m["DepthLB"], W=m["W"],
                mean_len=m["W"] / G.number_of_edges(), unique=len(set(pins.values())) == len(pins), nonint=nonint)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=os.path.join(DATA, "hal_runs.csv"))
    ap.add_argument("--out", default=os.path.join(DATA, "rank_test_per_run.csv"))
    args = ap.parse_args()
    runs = pd.read_csv(args.runs)
    runs = runs[runs.ok == True].reset_index(drop=True)  # noqa: E712
    rows = []
    for i, r in enumerate(runs.itertuples()):
        G, pos = placement(r.key, r.method, int(r.seed))
        s = geometric_score(G, pos)
        s.update(key=r.key, code=r.code, method=r.method, seed=int(r.seed), C_hw=r.hardware_complexity,
                 num_tiers=r.num_tiers, avg_coupler_length=r.avg_coupler_length)
        rows.append(s)
        if (i + 1) % 40 == 0:
            print(i + 1, "runs scored", flush=True)
    sc = pd.DataFrame(rows).drop_duplicates(subset=["key", "J", "F", "UB", "ParLB", "C_hw"]).reset_index(drop=True)
    sc.to_csv(args.out, index=False)
    print(len(runs), "runs ->", len(sc), "distinct (placement, C_hw) pairs")


if __name__ == "__main__":
    main()
