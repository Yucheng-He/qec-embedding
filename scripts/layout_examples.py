"""Routed layouts of representative codes (Sec. IV.A-B): total grid distance W
and ParLB for rectilinear/octilinear lattices in 2D and 3D."""
import argparse

from qec_embedding import codes
from qec_embedding.pipeline2d import embed_2d, compute_swap_metrics_2d, compute_footprint_metrics_2d
from qec_embedding.pipeline3d import embed_3d, compute_swap_metrics

CODES = {
    "R0": lambda: codes.happy_code(0),
    "R1": lambda: codes.happy_code(1),
    "R2": lambda: codes.happy_code(2),
    "R3": lambda: codes.happy_code(3),
    "surface9": codes.surface_code_9,
    "reed_muller15": codes.reed_muller_15,
    "toric288": codes.toric_code,
    "bb144": codes.bivariate_bicycle_code,
}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("code", choices=sorted(CODES))
    ap.add_argument("--scale", type=float, required=True)
    ap.add_argument("--geometry", choices=["rect", "oct"], default="oct")
    ap.add_argument("--dim", type=int, choices=[2, 3], default=2)
    args = ap.parse_args()
    G = CODES[args.code]()
    if args.dim == 2:
        pins, routes = embed_2d(G, geometry=args.geometry, scale=args.scale)
        m = compute_swap_metrics_2d(pins, routes, geometry=args.geometry)
        F = compute_footprint_metrics_2d(pins, routes)["Sites"]
    else:
        pins, routes = embed_3d(G, geometry=args.geometry, scale=args.scale)
        m = compute_swap_metrics(pins, routes, geometry=args.geometry)
        F = len(set(pins.values()) | {p for path in routes.values() for p in path})
    print(f"{args.code} {args.dim}D {args.geometry} s={args.scale}: "
          f"W={m['W']} LB={m['LB']} UB={m['UB']} ParLB={m['DepthLB']} F={F}")
