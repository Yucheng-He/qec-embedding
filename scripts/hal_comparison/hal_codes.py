"""Tanner graphs of the nine qLDPC codes, built with HAL's own code constructors.

Set the environment variable HAL_DIR to the root of a clone of
https://github.com/EQuS/HAL (we used commit 6fa604d).
"""
import os
import random

import numpy as np
from hal.utils.disk_utils import extract_code_parameters
from hal.codes.generalized_toric_codes import GeneralizedToricCode
from hal.codes.radial_codes import RadialCode
from hal.utils import graph_utils

HAL_DIR = os.environ.get("HAL_DIR", "HAL")
GT_PARAMS = extract_code_parameters(os.path.join(HAL_DIR, "hal", "codes", "gt_params.csv"))

# key -> description used in the paper
CODES = {
    "gt2": "BB [[18,4,4]]", "gt15": "BB [[72,8,8]]", "gt32": "BB [[144,12,12]]",
    "rad2_3": "radial [[24,2]]", "rad2_4": "radial [[32,2]]", "rad3_3": "radial [[54,8]]",
    "qtD4_3": "quantum Tanner [[36,8,3]]", "qtD6_3": "quantum Tanner n=54", "qtD8_3": "quantum Tanner n=72",
}


def generalized_toric(index):
    """Row `index` of HAL's generalized-toric parameter table. Returns (code, graph, qubit positions)."""
    cp = GT_PARAMS[index]
    a, b = cp["a_coeffs"]
    c, d = cp["b_coeffs"]
    code = GeneralizedToricCode.from_paper_parameters(a=a, b=b, c=c, d=d, lattice_vectors=(cp["a1"], cp["a2"]))
    pos = {n: code.get_qubit_pos(n) for n in code.graph.nodes()}
    return code, code.graph, pos


def radial(r, s, seed=1):
    np.random.seed(seed)
    random.seed(seed)
    code = RadialCode(r=r, s=s)
    return code, code.graph


def quantum_tanner(tag):
    base = os.path.join(HAL_DIR, "hal", "codes", "qTanner_pcms", tag)
    hx = np.loadtxt(f"{base}_Xstabs", dtype=int)
    hz = np.loadtxt(f"{base}_Zstabs", dtype=int)
    return (hx, hz), graph_utils.generate_tanner_graph(np.vstack((hx, hz)))


def get_code(key):
    """Return (name, Tanner graph, toric qubit positions or None)."""
    if key.startswith("gt"):
        _, G, pos = generalized_toric(int(key[2:]))
        return CODES[key], G, pos
    if key.startswith("rad"):
        r, s = map(int, key[3:].split("_"))
        _, G = radial(r, s)
        return CODES[key], G, None
    if key.startswith("qt"):
        _, G = quantum_tanner(key[2:])
        return CODES[key], G, None
    raise KeyError(key)
