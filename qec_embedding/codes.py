"""Codes used in the paper, returned as tripartite Tanner graphs."""
import numpy as np
import networkx as nx

from .tanner import generate_hx_hz, generate_tripartite_tanner_graph
from .happy import happy_stabilizers

REED_MULLER_15_STABILIZERS=[
"ZIZIZIZIZIZIZIZ",
"IZZIIZZIIZZIIZZ",
"IIIZZZZIIIIZZZZ",
"IIIIIIIZZZZZZZZ",
"IIZIIIZIIIZIIIZ",
"IIIIZIZIIIIIZIZ",
"IIIIIZZIIIIIIZZ",
"IIIIIIIIIZZIIZZ",

"IIIIIIIIIIIZZZZ",
"IIIIIIIIZIZIZIZ",
"XIXIXIXIXIXIXIX",
"IXXIIXXIIXXIIXX",
"IIIXXXXIIIIXXXX",
"IIIIIIIXXXXXXXX",
]


# [[9,1,3]] rotated surface code.
SURFACE_9_X = [[1, 1, 0, 1, 1, 0, 0, 0, 0], [0, 0, 1, 0, 0, 1, 0, 0, 0],
               [0, 0, 0, 1, 0, 0, 1, 0, 0], [0, 0, 0, 0, 1, 1, 0, 1, 1]]
SURFACE_9_Z = [[1, 1, 0, 0, 0, 0, 0, 0, 0], [0, 1, 1, 0, 1, 1, 0, 0, 0],
               [0, 0, 0, 1, 1, 0, 1, 1, 0], [0, 0, 0, 0, 0, 0, 0, 1, 1]]


def tanner_from_stabilizers(stabilizers):
    """Tanner graph of a list of Pauli strings."""
    hx, hz = generate_hx_hz(stabilizers)
    return generate_tripartite_tanner_graph(hx, hz)


def happy_code(radius):
    """HaPPY code of the given radius (R0 is the [[5,1,3]] code)."""
    return tanner_from_stabilizers(happy_stabilizers(radius))


def reed_muller_15():
    """[[15,1,3]] quantum Reed-Muller code."""
    return tanner_from_stabilizers(REED_MULLER_15_STABILIZERS)


def surface_code_9():
    return generate_tripartite_tanner_graph(SURFACE_9_X, SURFACE_9_Z)


def _shift(n, k):
    return np.roll(np.eye(n, dtype=np.uint8), k, axis=1)


def toric_code(L=12):
    """[[2L^2, 2, L]] toric code as the hypergraph product of two ring codes."""
    H = (np.eye(L, dtype=np.uint8) + _shift(L, 1)) % 2
    I = np.eye(L, dtype=np.uint8)
    hx = np.hstack([np.kron(H, I), np.kron(I, H.T)]) % 2
    hz = np.hstack([np.kron(I, H), np.kron(H.T, I)]) % 2
    return generate_tripartite_tanner_graph(hx.tolist(), hz.tolist())


def bivariate_bicycle_code(l=12, m=6, a=(('x', 3), ('y', 1), ('y', 2)),
                           b=(('y', 3), ('x', 1), ('x', 2))):
    """Bivariate bicycle code. The defaults give the [[144,12,12]] gross code
    (A = x^3 + y + y^2, B = y^3 + x + x^2, l = 12, m = 6)."""
    x = np.kron(_shift(l, 1), np.eye(m, dtype=np.uint8))
    y = np.kron(np.eye(l, dtype=np.uint8), _shift(m, 1))

    def poly(terms):
        out = np.zeros((l * m, l * m), dtype=np.int64)
        for var, power in terms:
            base = x if var == 'x' else y
            out = out + np.linalg.matrix_power(base.astype(np.int64), power)
        return (out % 2).astype(np.uint8)

    A, B = poly(a), poly(b)
    hx = np.hstack([A, B])
    hz = np.hstack([B.T, A.T])
    return generate_tripartite_tanner_graph(hx.tolist(), hz.tolist())
