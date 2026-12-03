"""Three-dimensional version of the pipeline (rectilinear or octilinear lattice)."""
from __future__ import annotations

import math
import statistics
from collections import Counter
from typing import Dict, List, Tuple, Optional, Sequence

import networkx as nx

try:
    from scipy.optimize import linear_sum_assignment  # type: ignore
    _HAS_SCIPY = True
except Exception:
    _HAS_SCIPY = False

from .pipeline2d import _solve_LAP

Coord3D = Tuple[int, int, int]
Path3D = List[Coord3D]


def l1_3d(a: Coord3D, b: Coord3D) -> int:
    return abs(a[0]-b[0]) + abs(a[1]-b[1]) + abs(a[2]-b[2])


def linf_3d(a: Coord3D, b: Coord3D) -> int:
    return max(abs(a[0]-b[0]), abs(a[1]-b[1]), abs(a[2]-b[2]))


def _dist_point_cell(t: Tuple[float,float,float], p: Coord3D, geometry: str) -> float:
    if geometry.lower().startswith("rect"):  # L1
        return abs(t[0]-p[0]) + abs(t[1]-p[1]) + abs(t[2]-p[2])
    return max(abs(t[0]-p[0]), abs(t[1]-p[1]), abs(t[2]-p[2]))


def _node_kind_3d(G: nx.Graph, n) -> int:
    """
    0=Qubit, 1=X-check, 2=Z-check
     G.nodes[n]['bipartite'] ∈ {0,1,2}
     'type'/'kind' 'q'/'x'/'z'
    """
    data = G.nodes[n]
    if 'bipartite' in data and data['bipartite'] in (0,1,2):
        return int(data['bipartite'])
    tag = (str(data.get('type') or data.get('kind') or '')).lower()
    if tag.startswith('q'): return 0
    if tag.startswith('x'): return 1
    if tag.startswith('z'): return 2
    return 0


def _split_tripartite_3d(G: nx.Graph):
    Q, X, Z = [], [], []
    for n in G.nodes():
        k = _node_kind_3d(G, n)
        (Q if k==0 else X if k==1 else Z).append(n)
    return Q, X, Z


def shortest_grid_path_3d(a: Coord3D, b: Coord3D, *, geometry: str = "oct") -> Path3D:
    """Canonical shortest grid path in 3D."""
    x, y, z = a
    x2, y2, z2 = b
    path: Path3D = [(x, y, z)]

    if geometry.lower().startswith("rect"):
        sx = 1 if x2 > x else -1 if x2 < x else 0
        while x != x2:
            x += sx
            path.append((x, y, z))
        sy = 1 if y2 > y else -1 if y2 < y else 0
        while y != y2:
            y += sy
            path.append((x, y, z))
        sz = 1 if z2 > z else -1 if z2 < z else 0
        while z != z2:
            z += sz
            path.append((x, y, z))
    else:
        while (x, y, z) != (x2, y2, z2):
            dx, dy, dz = x2 - x, y2 - y, z2 - z
            step_x = 0 if dx == 0 else (1 if dx > 0 else -1)
            step_y = 0 if dy == 0 else (1 if dy > 0 else -1)
            step_z = 0 if dz == 0 else (1 if dz > 0 else -1)
            x += step_x
            y += step_y
            z += step_z
            path.append((x, y, z))

    return path


def shortest_path_routes_3d(
    pins: Dict[int, Coord3D],
    nets: Sequence[Tuple[int, int]],
    *,
    geometry: str = "oct",
) -> Dict[Tuple[int, int], Path3D]:
    """Route every 3D net by the canonical geometry-aware shortest path."""
    routes: Dict[Tuple[int, int], Path3D] = {}
    for u, v in nets:
        routes[(min(u, v), max(u, v))] = shortest_grid_path_3d(pins[u], pins[v], geometry=geometry)
    return routes


def assign_to_grid_plain_3d(
    G: nx.Graph,
    raw: Dict[int, Tuple[float, float, float]],
    *,
    geometry: str = "oct",
    scale: float = 8.0,
    spacing: int = 1,
) -> Dict[int, Coord3D]:
    """
    Hungarian (LAP) legalization with auto-bbox.
     geometry  scale
    """
    K_PER_NODE = 24
    R_START, R_MAX = 1, 64
    R_GROW = 1.5
    RHO_TARGET = 0.28
    PAD_MIN, PAD_GROW, PAD_LIMIT = 3, 2, 2

    V = sorted(G.nodes())
    use_linf = geometry.lower().startswith("oct")
    dist_grid = (lambda a,b: max(abs(a[0]-b[0]),abs(a[1]-b[1]),abs(a[2]-b[2]))) if use_linf \
                else (lambda a,b: abs(a[0]-b[0])+abs(a[1]-b[1])+abs(a[2]-b[2]))

    p0: Dict[int, Coord3D] = {
        v: (int(round(raw[v][0]*scale)),
            int(round(raw[v][1]*scale)),
            int(round(raw[v][2]*scale)))
        for v in V
    }
    xs=[x for x,_,_ in p0.values()]; ys=[y for _,y,_ in p0.values()]; zs=[z for _,_,z in p0.values()]

    def compute_pad():
        rx = max(xs)-min(xs)+1; ry = max(ys)-min(ys)+1; rz = max(zs)-min(zs)+1
        vol = max(1, rx*ry*rz)
        target_vol = max(vol, int((len(V)/max(1e-6, RHO_TARGET))))
        side = int(math.ceil(target_vol ** (1/3)))
        inflate = max(0, int(math.ceil((side - max(rx,ry,rz)) / 2)))
        return max(PAD_MIN, inflate)

    pad = compute_pad()
    def rebuild_bbox(p):
        return (min(xs)-p, max(xs)+p, min(ys)-p, max(ys)+p, min(zs)-p, max(zs)+p)
    minx,maxx,miny,maxy,minz,maxz = rebuild_bbox(pad)

    def candidates(v: int, R: int) -> List[Coord3D]:
        cx,cy,cz = p0[v]; acc: List[Coord3D] = []
        if use_linf:
            for dx in range(-R,R+1):
                for dy in range(-R,R+1):
                    for dz in range(-R,R+1):
                        if max(abs(dx),abs(dy),abs(dz)) <= R:
                            gx,gy,gz = cx+dx*spacing, cy+dy*spacing, cz+dz*spacing
                            if (minx<=gx<=maxx and miny<=gy<=maxy and minz<=gz<=maxz):
                                acc.append((gx,gy,gz))
        else:
            for dx in range(-R,R+1):
                for dy in range(-R,R+1):
                    for dz in range(-R,R+1):
                        if abs(dx)+abs(dy)+abs(dz) <= R:
                            gx,gy,gz = cx+dx*spacing, cy+dy*spacing, cz+dz*spacing
                            if (minx<=gx<=maxx and miny<=gy<=maxy and minz<=gz<=maxz):
                                acc.append((gx,gy,gz))
        t = (raw[v][0]*scale, raw[v][1]*scale, raw[v][2]*scale)
        acc.sort(key=lambda gp: (_dist_point_cell(t, gp, geometry), gp))
        return acc[:K_PER_NODE]

    grow_try = 0
    while True:
        R = max(1, R_START)
        while True:
            cand = {v: candidates(v, R) for v in V}
            sites: List[Coord3D] = []; col: Dict[Coord3D,int] = {}
            for v in V:
                for gp in cand[v]:
                    if gp not in col: col[gp]=len(sites); sites.append(gp)

            if len(sites) < len(V):
                all_cells = [(x,y,z)
                             for x in range(minx, maxx+1, spacing)
                             for y in range(miny, maxy+1, spacing)
                             for z in range(minz, maxz+1, spacing)]
                def near_seed(p: Coord3D) -> float:
                    return min(_dist_point_cell((raw[u][0]*scale, raw[u][1]*scale, raw[u][2]*scale),
                                                p, geometry) for u in V)
                all_cells.sort(key=near_seed)
                for p in all_cells:
                    if p not in col:
                        col[p] = len(sites); sites.append(p)
                    if len(sites) >= len(V): break

            m = len(sites); BIG = 1e9
            C = [[BIG]*m for _ in range(len(V))]
            for i,v in enumerate(V):
                for j,gp in enumerate(sites):
                    C[i][j] = dist_grid(p0[v], gp) + 1e-9*j
            row2col = _solve_LAP(C)
            feasible = all(0 <= row2col[i] < m for i in range(len(V)))
            if feasible:
                return {v: sites[row2col[i]] for i,v in enumerate(V)}
            if R < R_MAX:
                R = min(R_MAX, int(R*R_GROW)+1)
                continue
            if grow_try >= PAD_LIMIT:
                raise RuntimeError("3D legalization failed: ran out of R/bbox while avoiding overlaps.")
            pad *= PAD_GROW
            minx,maxx,miny,maxy,minz,maxz = rebuild_bbox(pad)
            grow_try += 1
            break


def embed_3d(
    G: nx.Graph, *,
    geometry: str = "oct",   # "rect" or "oct"
    scale: float = 8.0,
    pos_attr: Optional[str] = None,
    use_mst: bool = False,
    seed: int = 42,
) -> Tuple[Dict[int, Coord3D], Dict[Tuple[int,int], Path3D]]:
    if not nx.is_connected(G):
        raise ValueError("Input graph must be connected.")

    nets = sorted((min(u,v), max(u,v))
                  for (u,v) in (nx.minimum_spanning_tree(G).edges() if use_mst else G.edges()))

    if pos_attr and all(pos_attr in G.nodes[n] for n in G.nodes):
        raw = {n: tuple(map(float, G.nodes[n][pos_attr])) for n in G.nodes}  # type: ignore
    else:
        try:
            raw = nx.spectral_layout(G, dim=3, scale=1.0, seed=seed)  # type: ignore
        except TypeError:
            import numpy as np; np.random.seed(seed)
            raw = nx.spectral_layout(G, dim=3, scale=1.0)  # type: ignore

    pins = assign_to_grid_plain_3d(G, raw, geometry=geometry, scale=scale)

    routes = shortest_path_routes_3d(pins, nets, geometry=geometry)
    return pins, routes


def compute_swap_metrics(
    pins: Dict[int, Coord3D], routes: Dict[Tuple[int,int], Path3D], *,
    geometry: str = "oct",
    with_return: bool = True,
    double_lb_for_return: bool = True
) -> Dict[str,int]:
    dist = linf_3d if geometry.lower().startswith("oct") else l1_3d
    W=0; LB=0
    for (u,v) in routes.keys():
        d = dist(pins[u], pins[v])
        W += d
        LB += max(0, d-1)
    UB=0; edge_load: Counter = Counter(); node_load: Counter = Counter()
    for path in routes.values():
        if not path or len(path) < 2: continue
        UB += (len(path)-1)
        for p in path: node_load[p]+=1
        for a,b in zip(path, path[1:]):
            e=(a,b) if a<=b else (b,a)
            edge_load[e]+=1
    EdgeLB = max(edge_load.values()) if edge_load else 0
    NodeLB = max(node_load.values()) if node_load else 0
    DepthLB = max(EdgeLB, NodeLB)
    if with_return:
        UB *= 2
        DepthLB *= 2
        if double_lb_for_return:
            LB *= 2
    return {"W":W,"LB":LB,"UB":UB,"EdgeLB":EdgeLB,"NodeLB":NodeLB,"DepthLB":DepthLB}
