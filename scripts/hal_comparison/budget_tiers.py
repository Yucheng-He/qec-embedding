"""Hardware-budget comparison (Sec. IV.D): range of C_hw and the minimum number of tiers per code.

    python budget_tiers.py [--data ../../data/hal_comparison]

Reads hal_runs.csv and writes hal_budget_tiers.csv with, for each code, the smallest and largest
C_hw of our placements (spectral, MDS, spring), the smallest C_hw over all HAL placements and over
HAL's default placement, and the smallest number of routing tiers for each. A budget on C_hw
admits a code if some placement of that code has C_hw below the budget.
"""
import argparse
import os

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ORDER = ["[[18, 4, 4]]", "[[72, 8, 8]]", "[[144, 12, 12]]", "radial r2 s3 [[24,2]]", "radial r2 s4 [[32,2]]",
         "radial r3 s3 [[54,8]]", "qTanner D4_3 n=36", "qTanner D6_3 n=54", "qTanner D8_3 n=72"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(HERE, "..", "..", "data", "hal_comparison"))
    args = ap.parse_args()
    raw = pd.read_csv(os.path.join(args.data, "hal_runs.csv"))
    for c in ["num_tiers", "hardware_complexity"]:
        raw[c] = pd.to_numeric(raw[c], errors="coerce")
    r = raw[raw.ok == True]  # noqa: E712
    hal = r[r.method.str.startswith("hal_")]
    ours = r[r.method.isin(["b1_spectral", "b1_mds", "b1_spring"])]
    out = []
    for c in ORDER:
        o = ours[ours.code == c]
        h = hal[hal.code == c]
        out.append({"code": c, "ours_min": o.hardware_complexity.min(), "ours_max": o.hardware_complexity.max(),
                    "HAL_min": h.hardware_complexity.min(),
                    "HAL_default_min": h[h.method == "hal_default"].hardware_complexity.min(),
                    "tiers_ours_min": o.num_tiers.min(), "tiers_HAL_min": h.num_tiers.min(),
                    "n_ours": len(o), "n_hal": len(h)})
    O = pd.DataFrame(out)
    print(O.round(4).to_string())
    O.to_csv(os.path.join(args.data, "hal_budget_tiers.csv"), index=False)


if __name__ == "__main__":
    main()
