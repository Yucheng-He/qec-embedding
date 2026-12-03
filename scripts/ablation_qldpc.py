"""Cross-stage ablation on the nine qLDPC codes (Table I).

Needs HAL for the code constructors (see scripts/hal_comparison/hal_codes.py).
Usage: python ablation_qldpc.py KEY [--geometry oct]
"""
import argparse
import json
import os
import sys
import time

import networkx as nx
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "hal_comparison"))
from hal_codes import CODES, generalized_toric, radial, quantum_tanner  # noqa: E402
from qec_embedding.baselines import ABLATION_CASES, evaluate_ablation_case  # noqa: E402


def graph_from_checks(hx, hz):
    hx = np.asarray(hx) % 2
    hz = np.asarray(hz) % 2
    n = hx.shape[1]
    G = nx.Graph()
    for q in range(n):
        G.add_node(q, type="q")
    for i, row in enumerate(hx):
        G.add_node(n + i, type="x")
        G.add_edges_from((n + i, int(q)) for q in np.nonzero(row)[0])
    for i, row in enumerate(hz):
        c = n + len(hx) + i
        G.add_node(c, type="z")
        G.add_edges_from((c, int(q)) for q in np.nonzero(row)[0])
    return G


def code_graph(key):
    if key.startswith("gt"):
        code, _, _ = generalized_toric(int(key[2:]))
        return graph_from_checks(code.matrix_x, code.matrix_z)
    if key.startswith("rad"):
        r, s = map(int, key[3:].split("_"))
        code, _ = radial(r, s)
        return graph_from_checks(code.matrix_x, code.matrix_z)
    (hx, hz), _ = quantum_tanner(key[2:])
    return graph_from_checks(hx, hz)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("key", choices=sorted(CODES))
    ap.add_argument("--geometry", default="oct")
    ap.add_argument("--outdir", default="data/qldpc_ablation")
    args = ap.parse_args()
    G = code_graph(args.key)
    assert nx.is_connected(G)
    N = G.number_of_nodes()
    out = []
    for case in ABLATION_CASES:
        for c in np.round(np.linspace(0.3, 1.5, 13), 2):
            t = time.time()
            r = evaluate_ablation_case(G, case, scale=float(c * np.sqrt(N)), geometry=args.geometry)
            r.update(code=CODES[args.key], key=args.key, N=N, fac=float(c), geometry=args.geometry, time=time.time() - t)
            out.append(r)
        print(args.key, case["key"], "done", flush=True)
    json.dump(out, open(os.path.join(args.outdir, f"abl_{args.key}_{args.geometry}.json"), "w"))
