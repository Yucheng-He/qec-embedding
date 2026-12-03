"""Within-stage substitution of the continuous embedding on the R2 HaPPY code (Fig. 9)."""
import argparse
import numpy as np

from qec_embedding import happy_code
from qec_embedding.baselines import sweep_ablation_cases
from qec_embedding.plotting import LAYOUT_VARIANT_CASES

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/happy/continuous_embedding_variant_results.csv")
    ap.add_argument("--plot", default=None)
    args = ap.parse_args()
    G = happy_code(2)
    scales = np.linspace(1.0, 21.0, 41)
    res = sweep_ablation_cases(G, scales=scales, cases=LAYOUT_VARIANT_CASES, geometry="oct",
                               wF=1.0, wUB=0.02, wPar=0.5, csv_path=args.out)
    if args.plot:
        from qec_embedding.plotting import plot_layout_variant_results
        plot_layout_variant_results(res, savepath=args.plot)
