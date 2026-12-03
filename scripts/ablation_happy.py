"""Cross-stage ablation on the R2 HaPPY code (Fig. 8 of the paper)."""
import argparse
import numpy as np

from qec_embedding import happy_code
from qec_embedding.baselines import sweep_ablation_cases, ABLATION_CASES

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/happy/ablation_study_results.csv")
    ap.add_argument("--plot", default=None, help="optional path for the figure")
    args = ap.parse_args()
    G = happy_code(2)
    scales = np.linspace(1.0, 21.0, 41)
    res = sweep_ablation_cases(G, scales=scales, cases=ABLATION_CASES, geometry="oct",
                               wF=1.0, wUB=0.02, wPar=0.5, csv_path=args.out)
    if args.plot:
        from qec_embedding.plotting import plot_ablation_results
        plot_ablation_results(res, title_prefix="Ablation", savepath=args.plot)
