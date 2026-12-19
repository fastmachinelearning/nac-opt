#!/usr/bin/env python3
import argparse
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm

PAIRS = [
    ("avg_resource", "val_acc"),
    ("clock_cycles", "val_acc"),
    ("avg_resource", "clock_cycles"),
]

#!/usr/bin/env python3
import argparse, pandas as pd, numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm

def main():
    ap = argparse.ArgumentParser(description="Plot Pareto architectures with trial legend")
    ap.add_argument("--csv", required=True, help="Path to pareto.csv")
    ap.add_argument("--out", default="pareto_plots.png", help="Output image")
    ap.add_argument("--fallback", choices=["auto","none","bops"], default="auto",
                    help="If avg_resource/clock_cycles missing, allow fallback to BOPs")
    args = ap.parse_args()

    df = pd.read_csv(args.csv)

    # figure out which axes are available
    has = {c: (c in df.columns and df[c].notna().any()) for c in
           ["avg_resource","clock_cycles","bops","val_acc"]}
    pairs = []
    if has["avg_resource"] and has["clock_cycles"] and has["val_acc"]:
        pairs = [("avg_resource","val_acc"), ("clock_cycles","val_acc"), ("avg_resource","clock_cycles")]
    elif args.fallback in ("auto","bops") and has["bops"] and has["val_acc"]:
        pairs = [("bops","val_acc")]
        # optionally also compare bops vs whichever HW col exists
        if has["avg_resource"]: pairs.append(("bops","avg_resource"))
        if has["clock_cycles"]: pairs.append(("bops","clock_cycles"))
    elif args.fallback == "none":
        raise SystemExit("[ERR] Missing avg_resource/clock_cycles and fallback disabled.")
    else:
        raise SystemExit("[ERR] Nothing to plot: required columns are empty.")

    # colors per trial
    trials = df["trial"].astype(str)
    uniq = sorted(set(trials), key=lambda t: (t != "Baseline", t))
    cmap = cm.get_cmap("tab20", len(uniq))
    color_map = {t: cmap(i) for i, t in enumerate(uniq)}

    fig, axes = plt.subplots(1, len(pairs), figsize=(6*len(pairs), 5), constrained_layout=True)
    if len(pairs) == 1: axes = [axes]

    for ax, (xcol, ycol) in zip(axes, pairs):
        for t in uniq:
            sub = df[df["trial"].astype(str) == t][[xcol, ycol]].dropna()
            if not sub.empty:
                ax.scatter(sub[xcol], sub[ycol], c=[color_map[t]],
                           s=50, edgecolors="k", alpha=0.85, label=t)
        ax.set_xlabel(f"{xcol} ({'minimize' if xcol!='val_acc' else 'maximize'})")
        ax.set_ylabel(f"{ycol} ({'minimize' if ycol!='val_acc' else 'maximize'})")
        ax.set_title(f"{xcol} vs {ycol}")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=min(6, len(uniq)), bbox_to_anchor=(0.5, 1.05))
    plt.savefig(args.out, dpi=150, bbox_inches="tight")
    print(f"[INFO] Saved {args.out} with pairs={pairs}")

if __name__ == "__main__":
    main()