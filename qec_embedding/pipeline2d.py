"""Two-dimensional pipeline: continuous embedding, Hungarian grid assignment,
canonical shortest-path routing, and the cost metrics of the paper."""
from __future__ import annotations

import math
from collections import Counter, deque
from typing import Dict, List, Tuple, Optional, Iterable

import networkx as nx
from networkx.drawing.layout import rescale_layout_dict

try:
    from scipy.optimize import linear_sum_assignment  # type: ignore
    _HAS_SCIPY = True
except Exception:
    _HAS_SCIPY = False

Coord = Tuple[int, int]
Path = List[Coord]


def l1(a: Coord, b: Coord) -> int:
    return abs(a[0]-b[0]) + abs(a[1]-b[1])


def linf(a: Coord, b: Coord) -> int:
    return max(abs(a[0]-b[0]), abs(a[1]-b[1]))


def _dist_point_to_cell(t: Tuple[float,float], p: Coord, geometry: str) -> float:
    return (abs(t[0]-p[0]) + abs(t[1]-p[1])) if geometry.startswith("rect") \
           else max(abs(t[0]-p[0]), abs(t[1]-p[1]))


def _node_kind(G: nx.Graph, n) -> int:
    data = G.nodes[n]
    if 'bipartite' in data and data['bipartite'] in (0,1,2):
        return int(data['bipartite'])
    t = (str(data.get('type') or data.get('kind') or '')).lower()
    if t.startswith('q'): return 0
    if t.startswith('x'): return 1
    if t.startswith('z'): return 2
    return 0


def split_tripartite(G: nx.Graph):
    Q,X,Z = [],[],[]
    for n in G.nodes():
        (Q if _node_kind(G,n)==0 else X if _node_kind(G,n)==1 else Z).append(n)
    return Q,X,Z


def _solve_LAP(cost: List[List[float]]) -> List[int]:
    n_rows, n_cols = len(cost), len(cost[0])
    if _HAS_SCIPY:
        import numpy as np
        C = np.asarray(cost, dtype=float)
        r, c = linear_sum_assignment(C)
        ans = [-1]*n_rows
        for i,j in zip(r,c): ans[int(i)] = int(j)
        return ans
    # networkx fallback
    B = nx.Graph()
    U = [("u",i) for i in range(n_rows)]
    V = [("v",j) for j in range(n_cols)]
    B.add_nodes_from(U, bipartite=0); B.add_nodes_from(V, bipartite=1)
    for i in range(n_rows):
        for j in range(n_cols):
            B.add_edge(U[i], V[j], weight=float(cost[i][j]))
    M = nx.algorithms.bipartite.minimum_weight_full_matching(B, top_nodes=U, weight="weight")
    ans = [-1]*n_rows
    for i in range(n_rows):
        mate = M.get(U[i])
        if mate and mate[0]=="v": ans[i] = mate[1]
    return ans


def assign_to_grid_plain(
    G: nx.Graph,
    raw: Dict[int, Tuple[float,float]],
    *,
    geometry: str = "oct",
    scale: float = 8.0,
    spacing: int = 1,
) -> Dict[int, Coord]:
    """
    Hungarian legalization with auto-bbox. Guarantees 1-to-1, no overlaps.
    Only 'geometry' and 'scale' are public knobs.
    """
    K_PER_NODE = 24
    R_MAX      = 64
    R_START    = 1
    R_GROW     = 1.5
    RHO_TARGET = 0.35
    PAD_MIN    = 4
    PAD_GROW   = 2
    PAD_LIMIT  = 2

    V = sorted(G.nodes())
    use_linf = not geometry.lower().startswith("rect")
    dist_grid = linf if use_linf else l1

    p0 = {v: (int(round(raw[v][0]*scale)), int(round(raw[v][1]*scale))) for v in V}
    xs = [x for x,_ in p0.values()]; ys = [y for _,y in p0.values()]

    # auto bbox padding
    def compute_pad():
        rx, ry = max(xs)-min(xs)+1, max(ys)-min(ys)+1
        area = max(1, rx*ry)
        target_area = max(area, int(math.ceil(len(V)/max(1e-6,RHO_TARGET))))
        side = int(math.ceil(target_area**0.5))
        return max(PAD_MIN, int(math.ceil((side - max(rx,ry)) / 2)))
    pad = compute_pad()
    minx, maxx = min(xs)-pad, max(xs)+pad
    miny, maxy = min(ys)-pad, max(ys)+pad

    def candidates(v: int, R: int) -> List[Coord]:
        cx, cy = p0[v]; acc=[]
        if use_linf:
            for dx in range(-R,R+1):
                for dy in range(-R,R+1):
                    if max(abs(dx),abs(dy))<=R:
                        gx,gy = cx+dx*spacing, cy+dy*spacing
                        if minx<=gx<=maxx and miny<=gy<=maxy: acc.append((gx,gy))
        else:
            for dx in range(-R,R+1):
                rem = R-abs(dx)
                for dy in range(-rem,rem+1):
                    gx,gy = cx+dx*spacing, cy+dy*spacing
                    if minx<=gx<=maxx and miny<=gy<=maxy: acc.append((gx,gy))
        t = (raw[v][0]*scale, raw[v][1]*scale)
        acc.sort(key=lambda gp: (_dist_point_to_cell(t, gp, geometry), gp))
        return acc[:K_PER_NODE]

    # bottleneck radius search + ensure column set ≥ n
    grow_try = 0
    while True:
        R = max(1, R_START)
        while True:
            cand = {v: candidates(v, R) for v in V}
            sites: List[Coord] = []; col: Dict[Coord,int] = {}
            for v in V:
                for gp in cand[v]:
                    if gp not in col: col[gp]=len(sites); sites.append(gp)

            if len(sites) < len(V):
                # fill from whole bbox by nearness to any seed
                all_cells = [(x,y)
                             for x in range(minx, maxx+1, spacing)
                             for y in range(miny, maxy+1, spacing)]
                def near_seed(p: Coord) -> float:
                    return min(_dist_point_to_cell((raw[u][0]*scale, raw[u][1]*scale), p, geometry) for u in V)
                all_cells.sort(key=near_seed)
                for p in all_cells:
                    if p not in col:
                        col[p] = len(sites); sites.append(p)
                    if len(sites) >= len(V): break

            # build cost (give every column a cost)
            m = len(sites); BIG = 1e9
            C = [[BIG]*m for _ in range(len(V))]
            for i,v in enumerate(V):
                for j,gp in enumerate(sites):
                    C[i][j] = dist_grid(p0[v], gp) + 1e-9*j
            row2col = _solve_LAP(C)
            feasible = all(0<=row2col[i]<m for i in range(len(V)))
            if feasible:
                return {v: sites[row2col[i]] for i,v in enumerate(V)}
            if R < R_MAX:
                R = min(R_MAX, int(R*R_GROW)+1)
                continue
            # grow bbox then retry
            if grow_try >= PAD_LIMIT:
                raise RuntimeError("Legalization failed: ran out of R/bbox while avoiding overlaps.")
            pad *= PAD_GROW
            minx, maxx = min(xs)-pad, max(xs)+pad
            miny, maxy = min(ys)-pad, max(ys)+pad
            grow_try += 1
            break


def _normalize_pos_dict(pos: Dict[int, Tuple[float, float]],
                        target_scale: float = 1.0) -> Dict[int, Tuple[float, float]]:
    """Center and scale so the largest axis-range = target_scale (mimics nx scale=1.0)."""
    xs = [p[0] for p in pos.values()]
    ys = [p[1] for p in pos.values()]
    cx, cy = (sum(xs) / len(xs), sum(ys) / len(ys))
    xs = [x - cx for x in xs]; ys = [y - cy for y in ys]
    rx = (max(xs) - min(xs)) if xs else 1.0
    ry = (max(ys) - min(ys)) if ys else 1.0
    r = max(rx, ry, 1e-12)
    out = {}
    for (n, (x, y)), X, Y in zip(pos.items(), xs, ys):
        out[n] = (X / r * target_scale, Y / r * target_scale)
    return out


def _normalize_unit_box(raw_pos: Dict[int, Tuple[float, float]]) -> Dict[int, Tuple[float, float]]:
    """Center to (0,0) and scale so max(|x|,|y|) == 1 (L_inf unit box)."""
    return rescale_layout_dict(raw_pos, scale=1.0)


def _mds_layout(G: nx.Graph, dim: int = 2) -> Dict[int, Tuple[float, float]]:
    """
    Classical MDS on all-pairs shortest-path distances (deterministic).
    Returns positions scaled to 'scale=1.0' convention for consistency.
    """
    import numpy as np
    nodes = list(G.nodes())
    n = len(nodes)
    # all-pairs shortest path lengths
    D = np.zeros((n, n), dtype=float)
    for i, u in enumerate(nodes):
        lengths = nx.single_source_shortest_path_length(G, u)
        for j, v in enumerate(nodes):
            D[i, j] = float(lengths[v])  # graph is connected by precheck

    # classical MDS: double centering on squared distances
    D2 = D ** 2
    J = np.eye(n) - np.ones((n, n)) / n
    B = -0.5 * J @ D2 @ J

    # eigen-decomposition
    w, V = np.linalg.eigh(B)              # guaranteed symmetric
    idx = np.argsort(w)[::-1]             # descending
    w = w[idx]; V = V[:, idx]
    w = np.clip(w[:dim], 0.0, None)       # guard tiny negatives
    L = np.diag(np.sqrt(w + 0.0))
    X = V[:, :dim] @ L                    # n x dim

    pos = {nodes[i]: (float(X[i, 0]), float(X[i, 1])) for i in range(n)}
    return _normalize_unit_box(pos)


def _layout2d(G: nx.Graph, *, layout: str = "spectral", seed: int = 42) -> Dict[int, Tuple[float, float]]:
    """
    Unified 2D layout front-end. Returns positions on a unit box (scale=1.0),
    so your external 'scale' knob keeps the same meaning across layouts.
    """
    L = (layout or "spectral").lower()
    if L in ("spectral", "eig"):
        try:
            return nx.spectral_layout(G, dim=2, scale=1.0, seed=seed)
        except TypeError:
            import numpy as np; np.random.seed(seed)
            return nx.spectral_layout(G, dim=2, scale=1.0)
    elif L in ("spring", "fr", "fruchterman", "fruchterman-reingold"):
        return nx.spring_layout(G, dim=2, scale=1.0, seed=seed)
    elif L in ("mds", "classical_mds"):
        return _mds_layout(G, dim=2)
    else:
        return nx.spring_layout(G, dim=2, scale=1.0, seed=seed)


def shortest_grid_path_2d(a: Coord, b: Coord, *, geometry: str = "oct") -> Path:
    """Canonical shortest grid path used by the main 2D embedding pipeline."""
    x, y = a
    x2, y2 = b
    path: Path = [(x, y)]

    if geometry.lower().startswith("rect"):
        sx = 1 if x2 > x else -1 if x2 < x else 0
        while x != x2:
            x += sx
            path.append((x, y))
        sy = 1 if y2 > y else -1 if y2 < y else 0
        while y != y2:
            y += sy
            path.append((x, y))
    else:
        while (x, y) != (x2, y2):
            dx, dy = x2 - x, y2 - y
            step_x = 0 if dx == 0 else (1 if dx > 0 else -1)
            step_y = 0 if dy == 0 else (1 if dy > 0 else -1)
            x += step_x
            y += step_y
            path.append((x, y))

    return path


def shortest_path_routes_2d(
    pins: Dict[int, Coord],
    nets: Iterable[Tuple[int, int]],
    *,
    geometry: str = "oct",
) -> Dict[Tuple[int, int], Path]:
    """Route every net by the canonical geometry-aware shortest path."""
    routes: Dict[Tuple[int, int], Path] = {}
    for u, v in nets:
        routes[(min(u, v), max(u, v))] = shortest_grid_path_2d(pins[u], pins[v], geometry=geometry)
    return routes


def embed_2d(
    G: nx.Graph,
    *,
    geometry: str = "oct",     # "rect" or "oct"
    scale: float = 8.0,
    layout: str = "spectral",  # "spectral" | "spring" | "mds"
    use_mst: bool = False,
    pos_attr: Optional[str] = None,
    seed: int = 42,
) -> Tuple[Dict[int,Coord], Dict[Tuple[int,int], Path]]:
    if not nx.is_connected(G):
        raise ValueError("Input graph must be connected.")
    nets = sorted((min(u,v), max(u,v))
                  for (u,v) in (nx.minimum_spanning_tree(G).edges() if use_mst else G.edges()))

    # continuous coords
    if pos_attr and all(pos_attr in G.nodes[n] for n in G.nodes):
        raw = {n: tuple(map(float, G.nodes[n][pos_attr])) for n in G.nodes}  # type: ignore
        raw = _normalize_pos_dict({n: (raw[n][0], raw[n][1]) for n in G.nodes()}, target_scale=1.0)
    else:
        raw = _layout2d(G, layout=layout, seed=seed)

    # assignment (plain + scale)
    pins = assign_to_grid_plain(G, raw, geometry=geometry, scale=scale)

    # routing: canonical geometry-aware shortest paths
    routes = shortest_path_routes_2d(pins, nets, geometry=geometry)
    return pins, routes


def compute_swap_metrics_2d(pins:Dict[int,Coord], routes:Dict[Tuple[int,int],Path], *,
                            geometry:str="oct", with_return:bool=True, double_lb_for_return:bool=True)->Dict[str,int]:
    dist = linf if geometry.lower().startswith("oct") else l1
    W=LB=UB=0; edge_load:Counter=Counter(); node_load:Counter=Counter()
    for (u,v),path in routes.items():
        d=dist(pins[u],pins[v]); W+=d; LB+=max(0,d-1)
        if path and len(path)>=2:
            UB += (len(path)-1)
            for p in path: node_load[p]+=1
            for a,b in zip(path,path[1:]):
                e=(a,b) if a<=b else (b,a); edge_load[e]+=1
    EdgeLB = max(edge_load.values()) if edge_load else 0
    NodeLB = max(node_load.values()) if node_load else 0
    DepthLB = max(EdgeLB, NodeLB)
    if with_return:
        UB *= 2; DepthLB *= 2
        if double_lb_for_return: LB *= 2
    return {"W":W,"LB":LB,"UB":UB,"EdgeLB":EdgeLB,"NodeLB":NodeLB,"DepthLB":DepthLB}


def compute_footprint_metrics_2d(
    pins: Dict[int, Coord],
    routes: Dict[Tuple[int,int], Path],
) -> Dict[str, float]:
    """Geometry-agnostic footprint on Z^2 using 4-neighbor connectivity."""
    # unique sites & edges
    S = set(pins.values())
    E = set()
    for path in routes.values():
        if not path: continue
        for p in path: S.add(p)
        for a,b in zip(path, path[1:]):
            E.add((a,b) if a <= b else (b,a))

    if not S:
        return {"Sites":0, "Edges":0, "BBoxW":0, "BBoxH":0, "BBoxArea":0,
                "Utilization":0.0, "HoleCells":0}

    xs = [x for x,_ in S]; ys = [y for _,y in S]
    minx,maxx = min(xs), max(xs)
    miny,maxy = min(ys), max(ys)
    BBoxW = maxx - minx + 1
    BBoxH = maxy - miny + 1
    BBoxArea = BBoxW * BBoxH
    Util = len(S) / BBoxArea if BBoxArea>0 else 0.0

    # 4-neighbor flood fill from bbox boundary
    blocked = S
    seen = set()
    q = deque()
    def push(p):
        if p not in blocked and p not in seen:
            seen.add(p); q.append(p)

    for x in range(minx, maxx+1):
        push((x, miny)); push((x, maxy))
    for y in range(miny, maxy+1):
        push((minx, y)); push((maxx, y))

    while q:
        x,y = q.popleft()
        for nx_,ny_ in ((x+1,y),(x-1,y),(x,y+1),(x,y-1)):
            if (minx <= nx_ <= maxx) and (miny <= ny_ <= maxy) and (nx_,ny_) not in blocked and (nx_,ny_) not in seen:
                seen.add((nx_,ny_)); q.append((nx_,ny_))

    HoleCells = 0
    for x in range(minx, maxx+1):
        for y in range(miny, maxy+1):
            if (x,y) not in blocked and (x,y) not in seen:
                HoleCells += 1

    return {
        "Sites": len(S), "Edges": len(E),
        "BBoxW": BBoxW, "BBoxH": BBoxH, "BBoxArea": BBoxArea,
        "Utilization": Util, "HoleCells": HoleCells,
    }


def evaluate_scale_cost_2d(
    G: nx.Graph,
    scale: float,
    *,
    geometry: str = "oct",
    wF: float = 1.0,
    wUB: float = 1.0,
    wPar: float = 1.0,
    # forwarded to embed_2d / compute_swap_metrics_2d
    embed_kwargs: Optional[dict] = None,
    metric_kwargs: Optional[dict] = None,
) -> dict:
    """
    Run a single evaluation at given `scale`.
    Returns a record dict with scale, F, UB, ParLB, cost (+ pins/routes if you need them).
    """
    embed_kwargs = {**(embed_kwargs or {})}
    metric_kwargs = {**(metric_kwargs or {})}

    # lock the geometry & scale for this eval (but keep your other defaults)
    embed_kwargs.update({"geometry": geometry, "scale": scale})

    # 1) embed + route using your existing API
    pins, routes = embed_2d(G, **embed_kwargs)

    # 2) metrics using your existing API
    m = compute_swap_metrics_2d(pins, routes, geometry=geometry, **metric_kwargs)
    fp = compute_footprint_metrics_2d(pins, routes)
    F = fp["Sites"]
    UB = m["UB"]
    ParLB = m["DepthLB"]

    cost = wF*F + wUB*UB + wPar*ParLB
    return {
        "scale": scale,
        "F": F,
        "UB": UB,
        "ParLB": ParLB,
        "cost": cost,
        "metrics": m,
        "footprint": fp,
        "pins": pins,
        "routes": routes,
    }


def optimize_scale_2d(
    G: nx.Graph,
    *,
    geometry: str = "oct",
    wF: float = 1.0,
    wUB: float = 1.0,
    wPar: float = 1.0,
    # search space — use either `scale_grid` or the coarse+refine ranges:
    scale_grid: Optional[Iterable[float]] = None,
    s_min: float = 0.5,
    s_max: float = 20.0,
    n_coarse: int = 21,       # number of coarse candidates (inclusive range)
    refine_rounds: int = 2,   # local refinements around the current best
    local_span: float = 2.0,  # +/- span for each refine window
    n_refine: int = 9,        # points per refine round
    # forwarded knobs
    embed_kwargs: Optional[dict] = None,
    metric_kwargs: Optional[dict] = None,
    keep_artifacts: bool = False,  # if True, keep pins/routes for best only
) -> dict:
    """
    Black-box search over scale to minimize linear cost.
    Returns: {
        "best_scale": float,
        "best_cost": float,
        "best_record": dict (from evaluate_scale_cost_2d),
        "trace": list of dicts (all tried candidates, sorted by scale)
    }
    """
    # build candidate list
    if scale_grid is not None:
        tried_scales = sorted(set(float(s) for s in scale_grid if s > 0))
    else:
        if n_coarse < 2:
            raise ValueError("n_coarse must be >= 2")
        step = (s_max - s_min) / (n_coarse - 1)
        tried_scales = [s_min + i*step for i in range(n_coarse)]

    # helper to eval with safety
    def _safe_eval(s: float) -> dict:
        try:
            rec = evaluate_scale_cost_2d(
                G, s, geometry=geometry, wF=wF, wUB=wUB, wPar=wPar,
                embed_kwargs=embed_kwargs, metric_kwargs=metric_kwargs
            )
            if not keep_artifacts:
                rec.pop("pins", None); rec.pop("routes", None)
            return rec
        except Exception as e:
            return {
                "scale": s, "F": float("inf"), "UB": float("inf"),
                "ParLB": float("inf"), "cost": float("inf"),
                "error": f"{type(e).__name__}: {e!r}"
            }

    # stage 1: coarse sweep
    trace = []
    for s in tried_scales:
        trace.append(_safe_eval(s))

    # stage 2..R: local refinements around the current best
    for _ in range(max(0, refine_rounds)):
        best = min(trace, key=lambda r: r["cost"])
        center = best["scale"]
        lo, hi = max(1e-6, center - local_span), center + local_span
        grid = [lo + i*(hi-lo)/(max(1, n_refine-1)) for i in range(n_refine)]
        existing = {round(r["scale"], 12) for r in trace}
        for s in grid:
            if round(s, 12) in existing:
                continue
            trace.append(_safe_eval(s))

    best = min(trace, key=lambda r: r["cost"])
    trace_sorted = sorted(trace, key=lambda r: r["scale"])

    return {
        "best_scale": best["scale"],
        "best_cost": best["cost"],
        "best_record": best,
        "trace": trace_sorted,
    }
