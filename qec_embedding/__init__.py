"""Constructive embedding of quantum error-correcting codes.

Stage 1: continuous embedding of the Tanner graph (spectral, spring, or MDS).
Stage 2: one-to-one grid assignment with the Hungarian algorithm.
Stage 3: canonical shortest-path routing on a rectilinear or octilinear lattice.
"""
from .codes import (happy_code, reed_muller_15, surface_code_9,
                    toric_code, bivariate_bicycle_code, tanner_from_stabilizers)
from .pipeline2d import (embed_2d, assign_to_grid_plain, compute_swap_metrics_2d,
                         compute_footprint_metrics_2d, evaluate_scale_cost_2d, optimize_scale_2d)
from .pipeline3d import embed_3d, compute_swap_metrics
