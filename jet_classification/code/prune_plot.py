#!/usr/bin/env python3
import os
import pandas as pd
import matplotlib.pyplot as plt
import mplhep as hep

# # set CMS style
# plt.style.use(hep.style.CMS)   # or hep.style.ROOT to match ROOT defaults

runs_dir = "runs"
files = {
    "Baseline":   os.path.join(runs_dir, "trial_Baseline_20250829_192722", "prune_log.csv"),
    "NAC":        os.path.join(runs_dir, "trial_449_20250829_192536", "prune_log.csv"),
    "SNAC-Pack":  os.path.join(runs_dir, "trial_479_20250829_192449", "prune_log.csv"),
}

colors = {
    "Baseline": "red",
    "NAC": "blue",
    "SNAC-Pack": "green",
}

os.makedirs("figures", exist_ok=True)

plt.figure()
best_xs = []

for label, path in files.items():
    if not os.path.isfile(path):
        print(f"warn: missing {path}")
        continue
    df = pd.read_csv(path)
    if "val_metric" in df.columns:
        df = df[df["val_metric"] == "categorical_accuracy"]
    sparsity = df["measured_sparsity"] if "measured_sparsity" in df.columns else df["target_sparsity"]
    x = sparsity * 100.0
    y = df["val_score"]

    # main line
    plt.plot(x, y, marker="o", linewidth=2, label=label, color=colors[label])

    # store best accuracy pruning % for this model
    best_idx = y.idxmax()
    best_xs.append(x.loc[best_idx])

# draw vertical dashed line at the common best pruning percentage
if best_xs:
    # they should be the same, but take the mean to be safe
    best_x = sum(best_xs) / len(best_xs)
    plt.axvline(best_x, color="black", linestyle="--", linewidth=1.2, label="best accuracy point")

plt.xlabel("% pruned")
plt.ylabel("accuracy")
plt.title("Pruning curves")
plt.legend()
plt.grid(True, linestyle="--", alpha=0.4)
plt.tight_layout()
plt.savefig("figures/pruning_curves.png", dpi=300)
plt.savefig("figures/pruning_curves.pdf")   # <--- add this
print("saved: figures/pruning_curves.png and figures/pruning_curves.pdf")