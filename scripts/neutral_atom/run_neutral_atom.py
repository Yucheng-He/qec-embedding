"""Shuttling costs of all placements of the nine qLDPC codes (Sec. IV.E and Fig. 11).

    python run_neutral_atom.py [--keys gt2 gt15 ...] [--out ../../data/neutral_atom/neutral_atom_costs.csv]

For every code, the placements are: our pipeline with spectral embedding, MDS, and spring layout
(one seed per HAL seed for spring); HAL's default placement (same seeds); HAL with its
Kamada-Kawai, spectral, and spring initial layouts; HAL's toric placement (BB codes only); and
random placements on the smallest square grid. Each placement gets its geometric cost J and the
shuttling costs A = T_ind, B = N_AOD, and D, averaged over five edge colorings of the code.
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import placements as S  # noqa: E402
import shuttling as M  # noqa: E402
DEFAULT_OUT = os.path.join(HERE, "..", "..", "data", "neutral_atom", "neutral_atom_costs.csv")


def candidates(G, tpos, ns):
    c = [("ours_spectral", 0, lambda s: S.our_positions(G, "spectral", seed=42)),
         ("ours_mds", 0, lambda s: S.our_positions(G, "mds", seed=42))]
    c += [("ours_spring", s, lambda s: S.our_positions(G, "spring", seed=42 + s)) for s in range(ns)]
    c += [("hal_default", s, lambda s: S.hal_positions(G, seed=s)) for s in range(ns)]
    c += [("hal_" + lay, 0, lambda s, lay=lay: S.hal_positions(G, seed=0, layout=lay))
          for lay in ["kamada_kawai", "spectral", "spring"]]
    if tpos is not None:
        c += [("toric", 0, lambda s: dict(tpos))]
    c += [("random", s, lambda s: S.random_positions(G, seed=s)) for s in range(ns)]
    return c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--keys", nargs="*", default=S.KEYS)
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--colorings", type=int, default=5)
    args = ap.parse_args()
    rows = []
    for key in args.keys:
        name, G, tpos = S.get_code(key)
        sch = M.schedules(G, n_sched=args.colorings)
        for meth, s, fn in candidates(G, tpos, S.NSEEDS[key]):
            pos = fn(s)
            assert len(set(pos.values())) == len(pos) == G.number_of_nodes()
            gc = S.geometric_cost(G, pos)
            cs = np.array([M.shuttle_cost(pos, sc) for sc in sch])
            rows.append(dict(key=key, code=name, method=meth, seed=s, **gc,
                             A=cs[:, 0].mean(), B=cs[:, 1].mean(), D=cs[:, 2].mean(),
                             A_sd=cs[:, 0].std(), B_sd=cs[:, 1].std()))
        print(key, "done", flush=True)
    pd.DataFrame(rows).to_csv(args.out, index=False)


if __name__ == "__main__":
    main()
