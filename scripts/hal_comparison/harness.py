"""Run HAL with its default placement, with our placement, or with the hybrid variant."""
import contextlib
import io
import random
import time

import networkx as nx
import numpy as np
from hal.hal import HardwareAwareLayout
from hal.settings import Settings
import hal.hal as halmod
import hal.placing.util as hal_placing

from qec_embedding.pipeline2d import _layout2d, assign_to_grid_plain


def relabel(G):
    nodes = list(G.nodes())
    idx = {n: i for i, n in enumerate(nodes)}
    Gi = nx.Graph()
    Gi.add_nodes_from(range(len(nodes)))
    Gi.add_edges_from((idx[u], idx[v]) for u, v in G.edges())
    return Gi, nodes


def our_positions(G, layout="spectral", scale=None, geometry="rect", seed=42):
    """Stages 1 and 2 of our pipeline: continuous embedding and Hungarian grid assignment.
    The default scale is s = 0.5 sqrt(|V_T|)."""
    Gi, nodes = relabel(G)
    raw = _layout2d(Gi, layout=layout, seed=seed)
    if scale is None:
        scale = 0.5 * np.sqrt(len(nodes))
    pins = assign_to_grid_plain(Gi, raw, geometry=geometry, scale=scale)
    return {nodes[i]: (int(p[0]), int(p[1])) for i, p in pins.items()}


def run_hal(G, name, custom_pos=None, layout=None, toric=False, quiet=True, seed=0, workdir="/tmp/haldb"):
    """Place, route, and benchmark one layout with HAL. Returns HAL's benchmark row."""
    random.seed(seed)
    np.random.seed(seed)
    st = Settings(verbose=False, save=False) if "save" in Settings.__dataclass_fields__ else Settings(verbose=False)
    if layout:
        st.layout = layout
    t = time.time()
    out = contextlib.redirect_stdout(io.StringIO()) if quiet else contextlib.nullcontext()
    err = contextlib.redirect_stderr(io.StringIO()) if quiet else contextlib.nullcontext()
    try:
        with out, err:
            h = HardwareAwareLayout(name=name, directory_path=workdir, tanner_graph=G, settings=st)
            if custom_pos is not None:
                h.place(custom_pos=custom_pos, toric_code=toric)
            else:
                h.place()
            h.route()
            r = h.benchmark()
        row = r.iloc[0].to_dict()
        row["ok"] = True
    except Exception as e:
        row = {"ok": False, "err": repr(e)[:200]}
    row["time"] = time.time() - t
    return row


_ORIGINAL_LAYOUT = hal_placing.get_systematic_unique_layout


def _our_planar_layout(layout="spectral", seed=42, geometry="rect"):
    def layout_fn(graph, grid_size=None, verbose=True):
        Gi, nodes = relabel(graph)
        raw = _layout2d(Gi, layout=layout, seed=seed)
        side = grid_size if grid_size else np.ceil(np.sqrt(len(nodes)))
        pins = assign_to_grid_plain(Gi, raw, geometry=geometry, scale=side / 2.0)
        return {nodes[i]: (int(p[0]), int(p[1])) for i, p in pins.items()}
    return layout_fn


def run_hal_hybrid(G, name, layout="spectral", seed=0):
    """HAL's default pipeline with only the Kamada-Kawai placement of the planar
    subgraph replaced by our embedding and grid assignment."""
    halmod.placing.get_systematic_unique_layout = _our_planar_layout(layout=layout, seed=42 + seed)
    try:
        return run_hal(G, name, seed=seed)
    finally:
        halmod.placing.get_systematic_unique_layout = _ORIGINAL_LAYOUT
