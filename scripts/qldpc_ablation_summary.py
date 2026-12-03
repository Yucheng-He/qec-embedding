"""Table I: minimum total cost J over scales for each pipeline, relative to Main."""
import glob
import json
import sys

import pandas as pd

CASES = ["main", "wo_continuous_embedding", "wo_grid_assignment", "wo_shortest_path_routing", "wo_all"]

if __name__ == "__main__":
    pattern = sys.argv[1] if len(sys.argv) > 1 else "data/qldpc_ablation/abl_*_oct.json"
    rows = []
    for f in glob.glob(pattern):
        rows += json.load(open(f))
    df = pd.DataFrame(rows)
    best = df.loc[df.groupby(["key", "case"]).J.idxmin()]
    J = best.pivot(index="key", columns="case", values="J")[CASES]
    P = best.pivot(index="key", columns="case", values="ParLB")
    T = J.div(J["main"], axis=0)
    T.insert(0, "J_main", J["main"])
    T["ParLB_astar/main"] = P["wo_shortest_path_routing"] / P["main"]
    print(T.round(2).to_string())
