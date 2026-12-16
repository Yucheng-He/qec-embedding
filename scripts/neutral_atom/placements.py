"""Placements and geometric cost for the neutral-atom comparison (Sec. IV.E of the paper).

Uses the code constructors and our stages 1-2 from ../hal_comparison. Set HAL_DIR as described
in the top-level README.
"""
import contextlib
import inspect
import io
import os
import random
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "hal_comparison"))

# Compatibility with qLDPC versions whose CSSCode does not accept every keyword HAL passes.
import qldpc.codes.common as _qc
if not hasattr(_qc, "_orig_csscode_init"):
    _qc._orig_csscode_init = _qc.CSSCode.__init__
    _sig = inspect.signature(_qc._orig_csscode_init)
    if not any(p.kind == p.VAR_KEYWORD for p in _sig.parameters.values()):
        def _init(self, *a, **k):
            for kk in list(k):
                if kk not in _sig.parameters:
                    k.pop(kk)
            return _qc._orig_csscode_init(self, *a, **k)
        _qc.CSSCode.__init__ = _init

import hal.hal as halmod
from hal.hal import HardwareAwareLayout
from hal.settings import Settings

from hal_codes import get_code  # noqa: F401  (re-exported)
from harness import relabel, our_positions  # noqa: F401
from qec_embedding.pipeline2d import (shortest_path_routes_2d, compute_swap_metrics_2d,
                                      compute_footprint_metrics_2d)

KEYS = ["gt2", "gt15", "gt32", "rad2_3", "rad2_4", "rad3_3", "qtD4_3", "qtD6_3", "qtD8_3"]
# Number of seeds for the randomized methods (HAL default, spring layout, random), as in the HAL comparison.
NSEEDS = {"gt2": 10, "rad2_3": 10, "rad2_4": 10, "qtD4_3": 10, "qtD6_3": 10,
          "gt15": 6, "rad3_3": 6, "qtD8_3": 6, "gt32": 3}


def hal_positions(G, seed=0, layout=None, workdir="/tmp/haldb"):
    """First-tier positions of HAL's own placement (default community layout, or `layout`)."""
    random.seed(seed)
    np.random.seed(seed)
    captured = {}
    orig = halmod.placing.rasterise

    def cap(positions, *a, **k):
        out = orig(positions, *a, **k)
        captured["pos"] = dict(out)
        return out

    halmod.placing.rasterise = cap
    try:
        st = Settings(verbose=False)
        if layout:
            st.layout = layout
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            h = HardwareAwareLayout(name="x", directory_path=workdir, tanner_graph=G, settings=st)
            h.place()
    finally:
        halmod.placing.rasterise = orig
    return {n: (int(round(p[0])), int(round(p[1]))) for n, p in captured["pos"].items()}


def random_positions(G, seed=0):
    """Random assignment of all vertices to distinct sites of the smallest square grid."""
    rng = np.random.default_rng(seed)
    nodes = list(G.nodes())
    L = int(np.ceil(np.sqrt(len(nodes))))
    sites = [(x, y) for x in range(L) for y in range(L)]
    pick = rng.permutation(len(sites))[:len(nodes)]
    return {n: sites[i] for n, i in zip(nodes, pick)}


def geometric_cost(G, pos, wF=1.0, wUB=0.02, wPar=0.5):
    """J = wF*F + wUB*UB + wPar*ParLB with shortest-path routing on the rectilinear lattice."""
    Gi, nodes = relabel(G)
    pins = {i: pos[nodes[i]] for i in range(len(nodes))}
    routes = shortest_path_routes_2d(pins, list(Gi.edges()), geometry="rect")
    m = compute_swap_metrics_2d(pins, routes, geometry="rect")
    fp = compute_footprint_metrics_2d(pins, routes)
    F, UB, Par = fp["Sites"], m["UB"], m["DepthLB"]
    return {"J": wF * F + wUB * UB + wPar * Par, "F": F, "UB": UB, "ParLB": Par, "W": m["W"]}
