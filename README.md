# qec-embedding

Code and data for *Constructively Embedding Quantum Error-Correcting Codes*
(Y. He and T. A. Brun).

The pipeline maps the Tanner graph of a quantum error-correcting code to a hardware lattice in three stages:

1. **Continuous embedding** of the Tanner graph: spectral embedding (default), spring layout, or classical MDS.
2. **Grid assignment**: one vertex per lattice site, minimizing the total displacement with the Hungarian algorithm.
3. **Path routing**: canonical shortest paths on a rectilinear (Manhattan) or octilinear (Chebyshev) lattice.

Layouts are compared by the footprint `F`, the communication proxies `W`, `LB`, `UB`, and the
parallel-time lower bound `ParLB`, combined into `J = wF*F + wUB*UB + wPar*ParLB`.

## Installation

```bash
pip install -e .
```

Python 3.10 or later. The HAL comparison additionally needs
[HAL](https://github.com/EQuS/HAL) (we used commit `6fa604d`) and its dependency `qLDPC` (0.0.28):

```bash
git clone https://github.com/EQuS/HAL.git && cd HAL && git checkout 6fa604d && pip install -e . && cd ..
export HAL_DIR=$PWD/HAL
```

## Quick start

```python
from qec_embedding import happy_code, embed_2d, compute_swap_metrics_2d, compute_footprint_metrics_2d

G = happy_code(2)                                   # R2 HaPPY code, 95 data qubits
pins, routes = embed_2d(G, geometry="oct", scale=15)
m = compute_swap_metrics_2d(pins, routes, geometry="oct")
F = compute_footprint_metrics_2d(pins, routes)["Sites"]
print(m["W"], m["UB"], m["DepthLB"], F)            # DepthLB is ParLB
```

## Reproducing the paper

| Result | Command | Data |
|---|---|---|
| Routed layouts, Sec. IV.A-B | `python scripts/layout_examples.py R2 --scale 15 --geometry rect` | |
| Cross-stage ablation, R2 HaPPY (Fig. 8) | `python scripts/ablation_happy.py --plot fig8.pdf` | `data/happy/ablation_study_results.csv` |
| Within-stage substitution (Fig. 9) | `python scripts/within_stage_happy.py --plot fig9.pdf` | `data/happy/continuous_embedding_variant_results.csv` |
| Cross-stage ablation, nine qLDPC codes (Table I) | `python scripts/ablation_qldpc.py gt32` for each code, then `python scripts/qldpc_ablation_summary.py` | `data/qldpc_ablation/` |
| HAL comparison (Fig. 10, Tables II-V) | `cd scripts/hal_comparison && python run_suite.py runs.csv gt2:b1_spectral:0 ...`, then `python summarize.py` and `python make_figure.py` | `data/hal_comparison/hal_runs.csv` |
| Rank test against HAL's hardware cost, terms of J, weight sweep (Sec. IV.D) | `cd scripts/hal_comparison && python rank_test_scores.py`, then `python rank_test_analysis.py` | `data/hal_comparison/rank_test_*.csv`, `termwise_by_code.csv`, `weight_sweep.csv` |
| Hardware budgets and routing tiers (Sec. IV.D) | `cd scripts/hal_comparison && python budget_tiers.py` | `data/hal_comparison/hal_budget_tiers.csv` |
| Neutral-atom shuttling model (Sec. IV.E, Fig. 11) | `cd scripts/neutral_atom && python run_neutral_atom.py`, then `python analyze_neutral_atom.py` | `data/neutral_atom/` |

The code keys of the nine qLDPC codes are listed in `scripts/hal_comparison/hal_codes.py`;
`run_suite.py` documents the methods and the seeds used in the paper.

### Neutral-atom shuttling model

`scripts/neutral_atom/shuttling.py` scores a placement for a neutral-atom array in which the data
atoms stay at their home sites and the check ancillas are shuttled. The data-check interactions are
split into gate layers by an edge coloring of the bipartite Tanner graph with Delta colors (Konig's
alternating-path method), using five random edge orders per code. In each layer every active ancilla
moves to its next data qubit, and all ancillas return home after the last layer. Two costs are
reported:

* `A` = T_ind: shuttling time when atoms move independently, the sum over layers of the largest
  sqrt(d), where d is the move length in lattice units (Xu et al., Nat. Phys. 20, 1084 (2024)).
* `B` = N_AOD: a lower bound on the number of collective AOD moves, the sum over layers of the number
  of distinct nonzero displacement vectors.

`run_neutral_atom.py` evaluates our placements (spectral, MDS, spring), HAL's placements, HAL's toric
placement of the BB codes, and random placements, with the same codes and seeds as the HAL comparison.
`analyze_neutral_atom.py` computes the within-code Spearman correlations with bootstrap intervals and
the comparisons reported in the paper.
The results in `data/neutral_atom/` were produced with Python 3.11, qLDPC 0.0.24, NumPy 2.4.6,
SciPy 1.17.1, and NetworkX 3.6.1 on Linux. HAL's randomized placements can differ slightly with other
versions.

### Note on spectral embeddings

Eigenvectors are defined only up to sign, and the sign returned by LAPACK can differ between
platforms and library builds. A sign flip reflects the continuous embedding, which changes the grid
assignment and the costs slightly. For example, the R2 HaPPY results in `data/happy/` are reproduced
exactly when the second spectral coordinate is negated relative to the NetworkX output on Linux with
NumPy 2.2. The qLDPC ablation and HAL results in `data/` were produced with NumPy 2.2.6,
SciPy 1.18.1, NetworkX 3.7, and scikit-learn 1.9.1 on Linux, and are reproduced exactly there.

## Conventions

* Tanner graphs are tripartite: data nodes (`bipartite=0`), X-check nodes (`bipartite=1`), and
  Z-check nodes (`bipartite=2`). For non-CSS generators, such as those of the HaPPY codes, the X
  and Z parts of each generator are placed on separate check nodes.
* `UB`, `LB`, and `ParLB` include the factor of two for a round-trip interaction.
* Continuous embeddings are centered and rescaled so that the largest coordinate magnitude is one
  before multiplying by the scale `s`.

## Layout of the repository

```
qec_embedding/   package: codes, Tanner graphs, 2D and 3D pipelines, ablation baselines, plotting
scripts/         one script per figure or table of the paper (HAL comparison and
                 neutral-atom model in their own folders)
data/            results used in the paper
```

## License

MIT (see `LICENSE`).
