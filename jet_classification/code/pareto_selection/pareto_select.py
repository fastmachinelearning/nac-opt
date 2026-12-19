#!/usr/bin/env python3
import argparse
import pandas as pd
import numpy as np

def pareto_mask(values: np.ndarray, maximize_flags):
    """Return boolean mask of Pareto-efficient points."""
    n, d = values.shape
    costs = values.copy().astype(float)
    for j, mx in enumerate(maximize_flags):
        if mx:
            costs[:, j] = -costs[:, j]
    mask = np.ones(n, dtype=bool)
    for i in range(n):
        if not mask[i]:
            continue
        dominated = False
        for k in range(n):
            if k == i or not mask[k]:
                continue
            if np.all(costs[k] <= costs[i]) and np.any(costs[k] < costs[i]):
                dominated = True
                break
        mask[i] = not dominated
    return mask

def main():
    ap = argparse.ArgumentParser(description="Select Pareto-optimal trials with accuracy threshold")
    ap.add_argument("--csv", required=True, help="Input trials.csv")
    ap.add_argument("--out", default="pareto.csv", help="Output pareto.csv")
    ap.add_argument("--acc-thresh", type=float, default=0.64,
                    help="Minimum val_acc required to be considered (default=0.64)")
    args = ap.parse_args()

    df = pd.read_csv(args.csv)

    # filter by accuracy threshold
    df = df[df["val_acc"] >= args.acc_thresh].reset_index(drop=True)

    obj_cols = ["val_acc", "avg_resource", "clock_cycles"]
    maximize_flags = [True, False, False]

    values = df[obj_cols].to_numpy()
    mask = pareto_mask(values, maximize_flags)
    pareto_df = df[mask]

    pareto_df.to_csv(args.out, index=False)
    print(f"[INFO] Selected {len(pareto_df)} Pareto-optimal models (val_acc ≥ {args.acc_thresh})")
    print(f"[INFO] Saved to {args.out}")

if __name__ == "__main__":
    main()