"""Ablation baselines (type-stratified initializer, greedy assignment,
congestion-aware A* routing) and the scale sweep used in the ablation studies."""
from __future__ import annotations

import csv
import heapq
import math
from collections import Counter

import networkx as nx

from .pipeline2d import (split_tripartite, assign_to_grid_plain, _normalize_pos_dict,
                         _layout2d, compute_swap_metrics_2d, compute_footprint_metrics_2d)

Coord2D = tuple[int, int]
Pins2D = dict[object, Coord2D]
Routes2D = dict[tuple[object, object], list[Coord2D]]


ASTAR_BASELINE_KWARGS = {
    "cong_pen": 1,
    "bend_pen": 2,
    "passes": 1,
    "retain_usage_between_passes": True,
    "usage_decay": 0.5,
}


WEIGHTS = {"wF": 1.0, "wUB": 0.02, "wPar": 0.5}


def type_stratified_layout(G: nx.Graph) -> dict[object, tuple[float, float]]:
    """
    Type-stratified layout: place qubit, X-check, and Z-check nodes on
    separate layers, ordered by node id. It preserves node-type information
    but ignores edge connectivity.
    """
    Q, X, Z = split_tripartite(G)
    layers = [(Q, 0.0), (X, 1.0), (Z, -1.0)]
    pos: dict[object, tuple[float, float]] = {}

    for nodes, y in layers:
        nodes = sorted(nodes)
        n = len(nodes)
        if n == 0:
            continue
        if n == 1:
            xs = [0.0]
        else:
            xs = [i - (n - 1) / 2 for i in range(n)]
        for node, x in zip(nodes, xs):
            pos[node] = (float(x), float(y))

    return _normalize_pos_dict(pos, target_scale=1.0)


def greedy_placement_legalization(
    G: nx.Graph,
    raw: dict[object, tuple[float, float]],
    *,
    geometry: str = "oct",
    scale: float = 10.0,
) -> Pins2D:
    """
    Greedy placement legalization: round each continuous coordinate to the
    nearest grid site, then resolve collisions by assigning the nearest
    unoccupied site in a deterministic order.
    """
    nodes = sorted(G.nodes(), key=lambda u: (raw[u][0], raw[u][1], str(u)))
    pins: Pins2D = {}
    occupied: set[Coord2D] = set()

    def dist(p: Coord2D, q: Coord2D) -> int:
        if geometry.lower().startswith("oct"):
            return max(abs(p[0] - q[0]), abs(p[1] - q[1]))
        return abs(p[0] - q[0]) + abs(p[1] - q[1])

    for u in nodes:
        target = (int(round(scale * raw[u][0])), int(round(scale * raw[u][1])))
        if target not in occupied:
            pins[u] = target
            occupied.add(target)
            continue

        chosen = None
        for R in range(1, max(16, int(4 * scale) + 16)):
            candidates: list[Coord2D] = []
            for dx in range(-R, R + 1):
                for dy in range(-R, R + 1):
                    if max(abs(dx), abs(dy)) != R:
                        continue
                    p = (target[0] + dx, target[1] + dy)
                    if p not in occupied:
                        candidates.append(p)
            if candidates:
                chosen = min(candidates, key=lambda p: (dist(p, target), p))
                break

        if chosen is None:
            raise RuntimeError(f"Greedy placement legalization failed for node {u!r}")
        pins[u] = chosen
        occupied.add(chosen)

    return pins


def shortest_path_routing(
    G: nx.Graph,
    pins: Pins2D,
    *,
    geometry: str = "oct",
) -> Routes2D:
    """
    Shortest-path routing: connect each edge by a shortest grid path.
    Under oct geometry this uses diagonal steps first; under rect geometry
    this is an L-shaped Manhattan path.
    """
    routes: Routes2D = {}

    for u, v in G.edges():
        x, y = pins[u]
        x2, y2 = pins[v]
        path = [(x, y)]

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

        routes[(min(u, v), max(u, v))] = path

    return routes


def astar_path_routing(
    G: nx.Graph,
    pins: Pins2D,
    *,
    geometry: str = "oct",
    cong_pen: int = ASTAR_BASELINE_KWARGS["cong_pen"],
    bend_pen: int = ASTAR_BASELINE_KWARGS["bend_pen"],
    passes: int = ASTAR_BASELINE_KWARGS["passes"],
    retain_usage_between_passes: bool = ASTAR_BASELINE_KWARGS["retain_usage_between_passes"],
    usage_decay: float | None = ASTAR_BASELINE_KWARGS["usage_decay"],
    margin: int = 5,
) -> Routes2D:
    """Congestion-aware A* routing baseline used to replace shortest-path routing."""
    moves = [(1, 0), (-1, 0), (0, 1), (0, -1)]
    if not geometry.lower().startswith("rect"):
        moves += [(1, 1), (1, -1), (-1, 1), (-1, -1)]

    xs, ys = zip(*pins.values())
    bbox = (min(xs) - margin, max(xs) + margin, min(ys) - margin, max(ys) + margin)
    usage: Counter[tuple[Coord2D, Coord2D]] = Counter()
    routes: Routes2D = {}

    def hfun(a: Coord2D, b: Coord2D) -> int:
        dx, dy = abs(a[0] - b[0]), abs(a[1] - b[1])
        return dx + dy if geometry.lower().startswith("rect") else max(dx, dy)

    def edge_cost(u: Coord2D, v: Coord2D, prev_dir: Coord2D | None) -> int:
        dv = (v[0] - u[0], v[1] - u[1])
        bend = 0 if prev_dir is None or dv == prev_dir else bend_pen
        cong = cong_pen * usage[(u, v)]
        return 1 + bend + cong

    def astar_one(s: Coord2D, g: Coord2D) -> list[Coord2D]:
        minx, maxx, miny, maxy = bbox
        pq: list[tuple[int, int, Coord2D, Coord2D | None]] = []
        heapq.heappush(pq, (hfun(s, g), 0, s, None))
        best: dict[Coord2D, int] = {s: 0}
        parent: dict[Coord2D, tuple[Coord2D | None, Coord2D | None]] = {s: (None, None)}
        closed: set[Coord2D] = set()

        while pq:
            _, gcost, cur, pdir = heapq.heappop(pq)
            if cur in closed or gcost != best.get(cur):
                continue
            if cur == g:
                path = [cur]
                while parent[cur][0] is not None:
                    cur = parent[cur][0]  # type: ignore[assignment]
                    path.append(cur)
                path.reverse()
                return path

            closed.add(cur)
            for dx, dy in moves:
                nxt = (cur[0] + dx, cur[1] + dy)
                if not (minx <= nxt[0] <= maxx and miny <= nxt[1] <= maxy):
                    continue
                if nxt in closed:
                    continue
                ndir = (dx, dy)
                ng = gcost + edge_cost(cur, nxt, pdir)
                if ng < best.get(nxt, math.inf):
                    best[nxt] = ng
                    parent[nxt] = (cur, ndir)
                    heapq.heappush(pq, (ng + hfun(nxt, g), ng, nxt, ndir))

        return shortest_path_routing(nx.Graph([(0, 1)]), {0: s, 1: g}, geometry=geometry)[(0, 1)]

    nets = sorted((min(u, v), max(u, v)) for u, v in G.edges())
    for pi in range(passes):
        routes.clear()
        if retain_usage_between_passes and pi > 0 and usage_decay is not None:
            usage = Counter({k: max(1, int(v * usage_decay)) for k, v in usage.items()})
        else:
            usage.clear()

        for u, v in nets:
            path = astar_one(pins[u], pins[v])
            for a, b in zip(path, path[1:]):
                usage[(a, b)] += 1
                usage[(b, a)] += 1
            routes[(u, v)] = path

    return routes


def continuous_embedding(G: nx.Graph, *, mode: str, seed: int = 42):
    if mode == "type-stratified":
        return type_stratified_layout(G)
    return _layout2d(G, layout=mode, seed=seed)


def grid_assignment(
    G: nx.Graph,
    raw: dict[object, tuple[float, float]],
    *,
    method: str,
    geometry: str,
    scale: float,
) -> Pins2D:
    if method == "hungarian":
        return assign_to_grid_plain(G, raw, geometry=geometry, scale=scale)
    if method == "greedy":
        return greedy_placement_legalization(G, raw, geometry=geometry, scale=scale)
    raise ValueError(f"Unknown grid assignment method: {method}")


def run_ablation_case(
    G: nx.Graph,
    *,
    embedding: str,
    assignment: str,
    routing: str,
    geometry: str,
    scale: float,
    seed: int = 42,
) -> tuple[Pins2D, Routes2D]:
    raw = continuous_embedding(G, mode=embedding, seed=seed)
    pins = grid_assignment(G, raw, method=assignment, geometry=geometry, scale=scale)

    if routing == "shortest":
        routes = shortest_path_routing(G, pins, geometry=geometry)
    elif routing == "astar":
        routes = astar_path_routing(G, pins, geometry=geometry)
    else:
        raise ValueError(f"Unknown routing method: {routing}")

    return pins, routes


ABLATION_CASES = [
    {
        "key": "main",
        "label": "Main",
        "embedding": "spectral",
        "assignment": "hungarian",
        "routing": "shortest",
    },
    {
        "key": "wo_continuous_embedding",
        "label": "w/o continuous embedding",
        "embedding": "type-stratified",
        "assignment": "hungarian",
        "routing": "shortest",
    },
    {
        "key": "wo_grid_assignment",
        "label": "w/o Hungarian",
        "embedding": "spectral",
        "assignment": "greedy",
        "routing": "shortest",
    },
    {
        "key": "wo_shortest_path_routing",
        "label": "w/o shortest-path routing",
        "embedding": "spectral",
        "assignment": "hungarian",
        "routing": "astar",
    },
    {
        "key": "wo_all",
        "label": "w/o all",
        "embedding": "type-stratified",
        "assignment": "greedy",
        "routing": "astar",
    },
]


def evaluate_ablation_case(
    G: nx.Graph,
    case: dict,
    *,
    scale: float,
    geometry: str = "oct",
    seed: int = 42,
    wF: float = WEIGHTS["wF"],
    wUB: float = WEIGHTS["wUB"],
    wPar: float = WEIGHTS["wPar"],
) -> dict:
    pins, routes = run_ablation_case(
        G,
        embedding=case["embedding"],
        assignment=case["assignment"],
        routing=case["routing"],
        geometry=geometry,
        scale=scale,
        seed=seed,
    )

    sw = compute_swap_metrics_2d(
        pins,
        routes,
        geometry=geometry,
        with_return=True,
        double_lb_for_return=True,
    )
    fp = compute_footprint_metrics_2d(pins, routes)

    F = float(fp["Sites"])
    UB = float(sw["UB"])
    ParLB = float(sw["DepthLB"])
    W = float(sw["W"])
    J = wF * F + wUB * UB + wPar * ParLB

    return {
        "case": case["key"],
        "label": case["label"],
        "scale": float(scale),
        "F": F,
        "UB": UB,
        "ParLB": ParLB,
        "W": W,
        "J": J,
    }


def sweep_ablation_cases(
    G: nx.Graph,
    *,
    scales,
    cases=ABLATION_CASES,
    geometry: str = "oct",
    seed: int = 42,
    wF: float = WEIGHTS["wF"],
    wUB: float = WEIGHTS["wUB"],
    wPar: float = WEIGHTS["wPar"],
    csv_path: str | None = "ablation_study_results.csv",
) -> dict[str, dict]:
    assert nx.is_connected(G), "Input graph must be connected."
    results: dict[str, dict] = {}
    all_rows: list[dict] = []

    print(f"[ablation] geometry={geometry} weights: wF={wF}, wUB={wUB}, wPar={wPar}")
    print(f"[routing] Main uses geometry-aware shortest-path routing; routing baseline uses A*: {ASTAR_BASELINE_KWARGS}")

    for case in cases:
        rows = []
        print(f"\n[{case['label']}]")
        for scale in scales:
            row = evaluate_ablation_case(
                G,
                case,
                scale=float(scale),
                geometry=geometry,
                seed=seed,
                wF=wF,
                wUB=wUB,
                wPar=wPar,
            )
            rows.append(row)
            all_rows.append(row)
            print(
                f"s={row['scale']:>5.2f} | F={row['F']:>6.1f} | UB={row['UB']:>6.1f} | "
                f"ParLB={row['ParLB']:>6.1f} | W={row['W']:>6.1f} | J={row['J']:>8.2f}"
            )

        best = min(rows, key=lambda r: r["J"])
        results[case["key"]] = {
            "label": case["label"],
            "rows": rows,
            "best": best,
            "s": [r["scale"] for r in rows],
            "J": [r["J"] for r in rows],
            "F": [r["F"] for r in rows],
            "UB": [r["UB"] for r in rows],
            "ParLB": [r["ParLB"] for r in rows],
            "W": [r["W"] for r in rows],
        }
        print(f"[best] s={best['scale']:.2f}, J={best['J']:.2f}")

    if csv_path:
        with open(csv_path, "w", newline="") as f:
            fieldnames = ["case", "label", "scale", "F", "UB", "ParLB", "W", "J"]
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(all_rows)
        print(f"\n[saved] CSV -> {csv_path}")

    return results
