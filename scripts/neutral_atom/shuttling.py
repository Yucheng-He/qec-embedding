"""Neutral-atom shuttling cost of a placement (Sec. IV.E and Appendix of the paper).

Model:
- Every Tanner-graph vertex has a home site given by the placement (lattice units).
- Data atoms stay at their home sites. Check ancillas are shuttled.
- All checks are measured in one phase (CSS gate-ordering constraints are not modeled).
- The data-check interactions are scheduled by a proper edge coloring of the bipartite Tanner
  graph with Delta colors (Delta = max degree). Each color is one gate layer: every
  active ancilla moves from where it is to the site of its next data qubit. After the last layer,
  all ancillas return home.
- Cost A = T_ind (independent tweezers): the moves of one layer run in parallel; a move of length d takes
  time proportional to sqrt(d) (cubic-spline / constant-jerk trajectories, Xu et al., Nat. Phys. 20,
  1084 (2024)). A = sum over layers (and the return step) of max_i sqrt(d_i), in units of
  sqrt(6 * spacing / a). Transfer and gate times are the same for every placement of a code and are
  omitted.
- Cost B = N_AOD (collective AOD moves, lower bound): atoms can share one AOD move only if they are
  displaced by the same vector. B = sum over layers (and the return step) of the number of distinct
  nonzero displacement vectors.
- D: total travel distance (sum of all move lengths).
"""
import numpy as np


def is_data(n):
    return bool(getattr(n, 'is_data'))


def bipartite_edge_coloring(edges, seed=0):
    """Proper edge coloring of a bipartite graph with Delta colors (Konig), via alternating-path swaps.
    edges: list of (check, data). Returns dict edge -> color."""
    rng = np.random.default_rng(seed)
    order = list(edges)
    rng.shuffle(order)
    at = {}  # node -> {color: neighbor}
    color = {}

    def free(n):
        c = 0
        used = at.get(n, {})
        while c in used:
            c += 1
        return c

    for (u, v) in order:
        at.setdefault(u, {}); at.setdefault(v, {})
        a = free(u)
        if a not in at[v]:
            pass
        else:
            b = free(v)
            # alternating a/b path starting at v along color a
            path = []
            x, c = v, a
            while c in at[x]:
                y = at[x][c]
                path.append((x, y, c))
                x = y
                c = b if c == a else a
            # swap colors a<->b along the path
            for (x, y, c) in path:
                del at[x][c]; del at[y][c]
            for (x, y, c) in path:
                nc = b if c == a else a
                at[x][nc] = y; at[y][nc] = x
                e = (x, y) if (x, y) in color else (y, x)
                color[e] = nc
        at[u][a] = v; at[v][a] = u
        color[(u, v)] = a
    return color


def schedules(G, n_sched=5):
    """For each phase (X checks, Z checks), n_sched layer schedules: list of layers, each a dict
    ancilla -> data."""
    out = []
    checks = [n for n in G.nodes() if not is_data(n)]
    # The X/Z label is not stored uniformly across the code constructors, so all checks are
    # scheduled together: Delta layers, Delta = maximum degree of the Tanner graph.
    phases = {'all': checks}
    for s in range(n_sched):
        sched = []
        for key, cs in phases.items():
            edges = [(c, d) for c in cs for d in G.neighbors(c)]
            col = bipartite_edge_coloring(edges, seed=s)
            ncol = max(col.values()) + 1
            layers = [dict() for _ in range(ncol)]
            for (c, d), k in col.items():
                layers[k][c] = d
            sched.append(layers)
        out.append(sched)
    return out


def shuttle_cost(pos, sched):
    """Costs A, B, D for one placement and one schedule (list of phases, each a list of layers)."""
    A = 0.0; B = 0; D = 0.0
    for layers in sched:
        cur = {}
        for layer in layers:
            vecs = set(); dmax = 0.0
            for anc, dat in layer.items():
                p = cur.get(anc, pos[anc]); q = pos[dat]
                v = (q[0] - p[0], q[1] - p[1])
                d = float(np.hypot(*v))
                if d > 0:
                    vecs.add(v); dmax = max(dmax, d); D += d
                cur[anc] = q
            A += np.sqrt(dmax); B += len(vecs)
        vecs = set(); dmax = 0.0
        for anc, p in cur.items():
            h = pos[anc]
            v = (h[0] - p[0], h[1] - p[1])
            d = float(np.hypot(*v))
            if d > 0:
                vecs.add(v); dmax = max(dmax, d); D += d
        A += np.sqrt(dmax); B += len(vecs)
    return A, B, D
