#!/usr/bin/env python3
import argparse
import itertools
import math
import os

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm
from matplotlib.colors import ListedColormap, Normalize
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401  # needed to enable 3D projection
import re

from matplotlib.ticker import PercentFormatter

from matplotlib.ticker import ScalarFormatter

import matplotlib as mpl

# Disable scientific notation globally
mpl.rcParams['axes.formatter.useoffset'] = False
mpl.rcParams['axes.formatter.use_locale'] = False
mpl.rcParams['axes.formatter.use_mathtext'] = False

PRETTY = {
    "val_acc": "Accuracy",
    "bops": "BOPs",
    "avg_resource": "Average Resources",
    "clock_cycles": "Clock Cycles",
}
def pname(c): 
    return PRETTY.get(c, c)

# import mplhep as hep #

# plt.style.use(hep.style.CMS) #


# Apply a seaborn-like style if available, otherwise fallback quietly
def _apply_seaborn_like_style():
    for style in [
        'seaborn-v0_8-whitegrid',
        'seaborn-whitegrid',
        'seaborn-v0_8',
        'seaborn',
    ]:
        try:
            plt.style.use(style)
            return
        except Exception:
            continue


_apply_seaborn_like_style()


def _pareto_mask(values: np.ndarray, maximize_flags):
    """Return a boolean mask of Pareto-efficient points.
    values: shape (n, d); maximize_flags: list[bool] length d.
    Uses weak dominance: a dominates b if a is <= b in all costs and < in at least one.
    """
    if values.ndim != 2:
        raise ValueError("values must be 2D")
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


def _compute_axis_bounds(df, cols, maximize, log_axes, exclude_worst: int, keep_baseline: bool = True):
    bounds = {}
    # precompute baseline mask once
    has_trial = ("trial" in df.columns)
    base_mask = (df["trial"] == "Baseline") if has_trial else None

    for idx, col in enumerate(cols):
        series = pd.to_numeric(df[col], errors='coerce').dropna()
        if log_axes[idx]:
            series = series[series > 0]
        if series.empty:
            bounds[col] = (None, None)
            continue
        values = series.values

        # exclude worst tail for bounds
        if 0 < exclude_worst < len(values):
            order = np.argsort(values)
            keep_idx = order[exclude_worst:] if maximize[idx] else order[: len(values) - exclude_worst]
            kept = values[keep_idx]
        else:
            kept = values

        lo = np.min(kept); hi = np.max(kept)

        # ensure baseline is included in bounds
        if keep_baseline and has_trial:
            bvals = pd.to_numeric(df.loc[base_mask, col], errors='coerce').dropna().values
            if log_axes[idx]:
                bvals = bvals[bvals > 0]
            if bvals.size:
                lo = min(lo, np.min(bvals))
                hi = max(hi, np.max(bvals))

        # padding
        if log_axes[idx]:
            lo = max(lo, np.nextafter(0, 1))
            if lo == hi:
                lo /= 1.1; hi *= 1.1
            else:
                lo /= 1.1; hi *= 1.1
        else:
            if lo == hi:
                lo -= 1e-6; hi += 1e-6
            else:
                span = hi - lo
                lo -= 0.05 * span; hi += 0.05 * span

        bounds[col] = (lo, hi)
    return bounds

def plot_pairwise(df, cols, maximize, out_png, legend_n=15, log_axes=None,
                  show_pareto=True, exclude_worst: int = 0):
    if log_axes is None:
        log_axes = [False] * len(cols)

    # Consistent axis bounds
    axis_bounds = _compute_axis_bounds(df, cols, maximize, log_axes, exclude_worst)

    # All 2D pairs; we’ll swap inside loop so val_acc (if present) is on Y
    pairs = list(itertools.combinations(range(len(cols)), 2))
    nplots = len(pairs)

    # --- layout: 1 row for plots + 1 narrow column for colorbar ---
    fig = plt.figure(figsize=(5 * nplots + 1.5, 5))  # a little extra width for cbar
    gs = fig.add_gridspec(nrows=1, ncols=nplots + 1,
                          width_ratios=[1] * nplots + [0.05],
                          wspace=0.25)

    has_trial_col = "trial" in df.columns
    baseline_df = df[df["trial"] == "Baseline"] if has_trial_col else pd.DataFrame()

    # Color mapping by trial
    colors = None
    cbar_vmin = cbar_vmax = None
    cbar_label = None
    if has_trial_col:
        def _trial_index(s: str):
            s = str(s)
            if s == "Baseline":
                return None
            m = re.search(r"\d+", s)
            if m:
                try:
                    return int(m.group(0))
                except Exception:
                    pass
            return None

        trial_labels = [t for t in df["trial"].astype(str).unique().tolist() if t != "Baseline"]
        extracted = [(t, _trial_index(t)) for t in trial_labels]

        if any(idx is not None for _, idx in extracted):
            numeric = sorted([(t, idx) for t, idx in extracted if idx is not None], key=lambda x: x[1])
            non_numeric = [t for t, idx in extracted if idx is None]
            ordered = [t for t, _ in numeric] + non_numeric
            if numeric:
                min_idx = numeric[0][1]; max_idx = numeric[-1][1]
            else:
                min_idx = 0; max_idx = max(1, len(ordered) - 1)
            def to_unit(t):
                idx = _trial_index(t)
                if idx is None:
                    pos = len(numeric) + non_numeric.index(t)
                    denom = max(1, len(ordered) - 1)
                    return pos / denom
                if max_idx == min_idx:
                    return 0.5
                return (idx - min_idx) / (max_idx - min_idx)
            cbar_vmin, cbar_vmax = (min_idx, max_idx)
            cbar_label = "Trial #"
        else:
            ordered = trial_labels
            def to_unit(t):
                pos = ordered.index(t)
                denom = max(1, len(ordered) - 1)
                return pos / denom
            cbar_vmin, cbar_vmax = (0, max(1, len(ordered) - 1))
            cbar_label = "Trial order"

        cmap_cont = cm.get_cmap('viridis')
        color_map = {t: cmap_cont(to_unit(t)) for t in ordered}
        colors = df["trial"].astype(str).map(lambda t: color_map.get(t, (0.3, 0.3, 0.3, 0.6)))

    val_idx_global = cols.index("val_acc") if "val_acc" in cols else None
    
    # # Generate a separate horizontal heatmap
    # if has_trial_col and cbar_vmin is not None and cbar_vmax is not None:
    #     horizontal_heatmap_png = out_png.replace(".png", "_heatmap_horizontal.png")
    #     fig, ax = plt.subplots(figsize=(8, 1))  # Adjust the size for a horizontal heatmap
    #     norm = Normalize(vmin=cbar_vmin, vmax=cbar_vmax)
    #     sm = cm.ScalarMappable(norm=norm, cmap=cmap_cont)
    #     sm.set_array([])

    #     # Add the horizontal colorbar
    #     cbar = fig.colorbar(sm, cax=ax, orientation='horizontal')
    #     cbar.set_label(cbar_label, fontsize=16)  # Increase font size for the label
    #     cbar.ax.tick_params(labelsize=14)  # Increase font size for the tick labels

    #     # Save the horizontal heatmap as a separate PNG
    #     plt.savefig(horizontal_heatmap_png, dpi=150, bbox_inches='tight')
    #     plt.close(fig)  # Close the figure to free memory
    #     print(f"[INFO] Saved horizontal heatmap to {horizontal_heatmap_png}")

    # --- draw each subplot in its own GridSpec cell ---
    for k, (i, j) in enumerate(pairs):
        # ensure val_acc on Y when present
        a_idx, b_idx = i, j
        if val_idx_global is not None and a_idx == val_idx_global:
            a_idx, b_idx = b_idx, a_idx
        a, b = cols[a_idx], cols[b_idx]

        ax = fig.add_subplot(gs[0, k])

        # scatter
        if colors is not None:
            ax.scatter(df[a], df[b], c=list(colors), alpha=0.8, edgecolors='none', label=None)
        else:
            ax.scatter(df[a], df[b], alpha=0.8, edgecolors='none', label=None)

        # baseline
        if not baseline_df.empty:
            ax.scatter(baseline_df[a], baseline_df[b], color='red', marker='*', s=220,
                       label="Baseline", zorder=5)

        # # labels / title
        # ax.set_xlabel(f"{a} ({'maximize' if maximize[a_idx] else 'minimize'})")
        # ax.set_ylabel(f"{b} ({'maximize' if maximize[b_idx] else 'minimize'})")
        # ax.set_title(f"{a} vs {b}")

        # ax.set_xlabel(f"{pname(a)} ({'maximize' if maximize[a_idx] else 'minimize'})")
        # ax.set_ylabel(f"{pname(b)} ({'maximize' if maximize[b_idx] else 'minimize'})")
        # ax.set_title(f"{pname(a)} vs {pname(b)}")

        ax.set_xlabel(f"{pname(a)}")  # Remove (maximize/minimize)
        ax.set_ylabel(f"{pname(b)}")  # Remove (maximize/minimize)
        # ax.set_title(f"{pname(a)} vs {pname(b)}")  # Keep the title as is

        # # Disable scientific notation on both axes
        # ax.xaxis.set_major_formatter(ScalarFormatter(useOffset=False))
        # ax.yaxis.set_major_formatter(ScalarFormatter(useOffset=False))
        # ax.ticklabel_format(style='plain', axis='both')  # Ensure plain formatting for both axes

        # from matplotlib.ticker import LogFormatter

        # # Use LogFormatter to display plain numbers
        # ax.xaxis.set_major_formatter(LogFormatter(labelOnlyBase=False))
        # ax.yaxis.set_major_formatter(LogFormatter(labelOnlyBase=False))

        # # log scales
        # if log_axes[a_idx]:
        #     ax.set_xscale('log')
        # if log_axes[b_idx]:
        #     ax.set_yscale('log')

        # bounds
        bx = axis_bounds.get(a, (None, None))
        by = axis_bounds.get(b, (None, None))
        if bx[0] is not None and bx[1] is not None:
            ax.set_xlim(bx[0], bx[1])
        if by[0] is not None and by[1] is not None:
            ax.set_ylim(by[0], by[1])

        # pareto
        if show_pareto:
            vals = np.stack([df[a].to_numpy(), df[b].to_numpy()], axis=1)
            mask = _pareto_mask(vals, [maximize[a_idx], maximize[b_idx]])
            pareto_pts = vals[mask]
            order = np.argsort(pareto_pts[:, 0] if not maximize[a_idx] else -pareto_pts[:, 0])
            pareto_sorted = pareto_pts[order]
            ax.plot(pareto_sorted[:, 0], pareto_sorted[:, 1], color='black', linewidth=2,
                    label='Pareto front', zorder=6)
            ax.scatter(pareto_pts[:, 0], pareto_pts[:, 1], facecolors='none',
                       edgecolors='black', s=50, zorder=6)

        # minimal legend
        if has_trial_col:
            handles, labels = [], []
            if not baseline_df.empty:
                handles.append(plt.Line2D([0], [0], marker='*', color='w',
                                          markerfacecolor='red', markersize=12, linestyle='None'))
                labels.append('Baseline')
            if show_pareto:
                handles.append(plt.Line2D([0], [0], color='black', linewidth=2))
                labels.append('Pareto front')
            if handles:
                ax.legend(handles, labels, loc='best', fontsize=8, frameon=True)

    # --- colorbar in dedicated rightmost column (aligned with plots) ---
    if has_trial_col and cbar_vmin is not None and cbar_vmax is not None and cbar_vmax > cbar_vmin:
        norm = Normalize(vmin=cbar_vmin, vmax=cbar_vmax)
        sm = cm.ScalarMappable(norm=norm, cmap=cmap_cont)
        sm.set_array([])
        cax = fig.add_subplot(gs[0, -1])
        cbar = fig.colorbar(sm, cax=cax)
        cbar.set_label(cbar_label, fontsize=8)

    # plt.savefig(out_png, dpi=150, bbox_inches='tight')
    # print(f"[INFO] Saved plots to {out_png}")

    # --- save both PNG and PDF ---
    plt.savefig(out_png, dpi=150, bbox_inches='tight')
    base, _ = os.path.splitext(out_png)
    out_pdf = base + ".pdf"
    plt.savefig(out_pdf, bbox_inches='tight')

    print(f"[INFO] Saved plots to {out_png} and {out_pdf}")


def plot_3d(df, cols3, maximize3, out_png3, legend_n=15, log_axes=None, show_pareto=True, exclude_worst: int = 0):
    if len(cols3) != 3 or len(maximize3) != 3:
        raise ValueError("plot_3d requires exactly three columns and three maximize flags")
    if log_axes is None:
        log_axes = [False, False, False]

    a, b, c = cols3

    # color mapping by trial (same scheme as 2D)
    has_trial_col = "trial" in df.columns
    baseline_df = df[df["trial"] == "Baseline"] if has_trial_col else pd.DataFrame()

    if has_trial_col:
        def _trial_index(s: str):
            s = str(s)
            if s == "Baseline":
                return None
            m = re.search(r"\d+", s)
            if m:
                try:
                    return int(m.group(0))
                except Exception:
                    pass
            return None

        trial_labels = [t for t in df["trial"].astype(str).unique().tolist() if t != "Baseline"]
        extracted = [(t, _trial_index(t)) for t in trial_labels]
        if any(idx is not None for _, idx in extracted):
            numeric = sorted([(t, idx) for t, idx in extracted if idx is not None], key=lambda x: x[1])
            non_numeric = [t for t, idx in extracted if idx is None]
            ordered = [t for t, _ in numeric] + non_numeric
            if numeric:
                min_idx = numeric[0][1]
                max_idx = numeric[-1][1]
            else:
                min_idx = 0
                max_idx = max(1, len(ordered) - 1)
            def to_unit(t):
                idx = _trial_index(t)
                if idx is None:
                    pos = len(numeric) + non_numeric.index(t)
                    denom = max(1, len(ordered) - 1)
                    return pos / denom
                if max_idx == min_idx:
                    return 0.5
                return (idx - min_idx) / (max_idx - min_idx)
            cbar_vmin, cbar_vmax = (min_idx, max_idx)
            cbar_label = "Trial #"
        else:
            ordered = trial_labels
            def to_unit(t):
                pos = ordered.index(t)
                denom = max(1, len(ordered) - 1)
                return pos / denom
            cbar_vmin, cbar_vmax = (0, max(1, len(ordered) - 1))
            cbar_label = "Trial order"

        cmap_cont = cm.get_cmap('viridis')
        color_map = {t: cmap_cont(to_unit(t)) for t in ordered}
        colors = df["trial"].astype(str).map(lambda t: color_map.get(t, (0.3, 0.3, 0.3, 0.6)))
    else:
        color_map = {}
        colors = None
        cbar_vmin = cbar_vmax = None
        cbar_label = None

    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, projection='3d')

    # plot all points
    if colors is not None:
        ax.scatter(df[a], df[b], df[c], c=list(colors), alpha=0.85, depthshade=True, edgecolors='none')
    else:
        ax.scatter(df[a], df[b], df[c], alpha=0.85, depthshade=True, edgecolors='none')

    # overlay baseline star
    if not baseline_df.empty:
        ax.scatter(baseline_df[a], baseline_df[b], baseline_df[c], color='red', marker='*', s=220, label='Baseline', depthshade=False, zorder=7)

    ax.set_xlabel(f"{a} ({'maximize' if maximize3[0] else 'minimize'})")
    ax.set_ylabel(f"{b} ({'maximize' if maximize3[1] else 'minimize'})")
    ax.set_zlabel(f"{c} ({'maximize' if maximize3[2] else 'minimize'})")
    ax.set_title(f"3D: {a} vs {b} vs {c}")

    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.0f}"))
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.0f}"))
    ax.zaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.0f}"))

    from matplotlib.ticker import FuncFormatter

    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:.2f}"))  # Two decimals
    ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:.2f}"))  # Two decimals

    if log_axes[0]:
        ax.set_xscale('log')
    if log_axes[1]:
        ax.set_yscale('log')
    if log_axes[2]:
        ax.set_zscale('log')

    # Apply axis limits to exclude worst outliers
    bounds3 = _compute_axis_bounds(df, cols3, maximize3, log_axes, exclude_worst)
    bx = bounds3.get(a, (None, None))
    by = bounds3.get(b, (None, None))
    bz = bounds3.get(c, (None, None))
    if bx[0] is not None and bx[1] is not None:
        ax.set_xlim(bx[0], bx[1])
    if by[0] is not None and by[1] is not None:
        ax.set_ylim(by[0], by[1])
    if bz[0] is not None and bz[1] is not None:
        ax.set_zlim(bz[0], bz[1])

    # Optional: highlight Pareto-efficient points in 3D (first three columns)
    if show_pareto:
        vals3 = np.stack([df[a].to_numpy(), df[b].to_numpy(), df[c].to_numpy()], axis=1)
        mask3 = _pareto_mask(vals3, maximize3)
        pe = df.loc[mask3, [a, b, c]]
        ax.scatter(pe[a], pe[b], pe[c], facecolors='none', edgecolors='black', s=40, depthshade=False, zorder=8, label='Pareto')

    # legend (subset to avoid clutter)
    if has_trial_col:
        handles = []
        labels = []
        if not baseline_df.empty:
            handles.append(plt.Line2D([0], [0], marker='*', color='w', markerfacecolor='red', markersize=12, linestyle='None'))
            labels.append('Baseline')
        if show_pareto:
            handles.append(plt.Line2D([0], [0], color='black', linewidth=2))
            labels.append('Pareto front')
        if handles:
            ax.legend(handles, labels, loc='best', fontsize=8, frameon=True)

    # Add a colorbar indicating trial ranges
    if has_trial_col and cbar_vmin is not None and cbar_vmax is not None and cbar_vmax > cbar_vmin:
        norm = Normalize(vmin=cbar_vmin, vmax=cbar_vmax)
        sm = cm.ScalarMappable(norm=norm, cmap=cmap_cont)
        sm.set_array([])
        fig = plt.gcf()
        # cbar = fig.colorbar(sm, ax=ax)
        # cbar.set_label(cbar_label)

        # Add a new small axes in the bottom-right corner: [left, bottom, width, height]
        cax = fig.add_axes([0.85, 0.05, 0.03, 0.3])  
        # (tweak numbers until it looks good: values are in figure fraction)

        cbar = fig.colorbar(sm, cax=cax)
        cbar.set_label(cbar_label, fontsize=8)

    plt.tight_layout()
    plt.savefig(out_png3, dpi=150)
    print(f"[INFO] Saved 3D plot to {out_png3}")


def main():
    ap = argparse.ArgumentParser(description="Plot objective scatter plots from trials.csv with optional Pareto overlay")
    ap.add_argument("--csv", type=str, required=True, help="Path to trials.csv")
    ap.add_argument("--cols", type=str,
                    default="val_acc,avg_resource,clock_cycles",
                    help="Comma-separated list of columns to plot")
    ap.add_argument("--maximize", type=str,
                    default="True,False,False",
                    help="Comma separated booleans for whether to maximize each col")
    ap.add_argument("--log_axes", type=str,
                    default="True,True,True",
                    help="Comma separated booleans for whether to log-scale each axis (default: True,True,True)")
    ap.add_argument("--name", type=str, default="objectives_pairwise.png",
                    help="Name of output PNG (default: objectives_pairwise.png)")
    ap.add_argument("--legend_n", type=int, default=10, help="Max number of trial entries to show in legend per subplot")
    ap.add_argument("--exclude_worst", type=int, default=2, help="Exclude the worst N points per axis from bounds (default: 5; does not remove points)")
    ap.add_argument("--pareto", dest="pareto", action="store_true", default=True, help="Overlay Pareto front on plots (default: on)")
    ap.add_argument("--no-pareto", dest="pareto", action="store_false", help="Disable Pareto overlay")
    ap.add_argument("--plot3d", action="store_true", default=True,
                    help="Also save a 3D scatter using the first three columns in --cols")
    ap.add_argument("--name3d", type=str, default="objectives_3d.png",
                    help="Output PNG filename for 3D plot")
    args = ap.parse_args()

    df = pd.read_csv(args.csv)

    # cols = [c.strip() for c in args.cols.split(",")]
    # maximize = [s.strip().lower() == "true" for s in args.maximize.split(",")]
    # log_axes = [s.strip().lower() == "true" for s in args.log_axes.split(",")]

    # missing = [c for c in cols if c not in df.columns]
    # if missing:
    #     raise ValueError(f"Missing columns in CSV: {missing}")

    # outdir = os.path.dirname(os.path.abspath(args.csv))
    # out_png = os.path.join(outdir, args.name)

    # plot_pairwise(df, cols, maximize, out_png, legend_n=args.legend_n, log_axes=log_axes, show_pareto=args.pareto, exclude_worst=args.exclude_worst)

    # if args.plot3d and len(cols) >= 3:
    #     cols3 = cols[:3]
    #     max3 = maximize[:3]
    #     # log3 = log_axes[:3] if len(log_axes) >= 3 else [False, False, False]
    #     # out_png3 = os.path.join(outdir, args.name3d)
    #     # plot_3d(df, cols3, max3, out_png3, legend_n=args.legend_n, log_axes=log3, show_pareto=args.pareto, exclude_worst=args.exclude_worst)
    #     out_png3 = os.path.join(outdir, args.name3d)
    #     plot_3d(df, cols3, max3, out_png3, legend_n=args.legend_n,
    #             log_axes=[False, False, False],  # force linear axes
    #             show_pareto=args.pareto,
    #             exclude_worst=args.exclude_worst)

    cols = [c.strip() for c in args.cols.split(",")]
    maximize = [s.strip().lower() == "true" for s in args.maximize.split(",")]
    log_axes = [s.strip().lower() == "true" for s in args.log_axes.split(",")]

    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns in CSV: {missing}")

    outdir = os.path.dirname(os.path.abspath(args.csv))

    # Create separate plots for each pair of columns
    for i, col_x in enumerate(cols):
        for j, col_y in enumerate(cols):
            if i >= j:  # Avoid duplicate pairs and diagonal
                continue

            # Generate output filename for each pair
            out_png = os.path.join(outdir, f"{col_x}_vs_{col_y}.png")

            # Plot the pair
            plot_pairwise(
                df,
                [col_x, col_y],
                [maximize[i], maximize[j]],
                out_png,
                legend_n=args.legend_n,
                log_axes=[log_axes[i], log_axes[j]],
                show_pareto=args.pareto,
                exclude_worst=args.exclude_worst,
            )
            print(f"[INFO] Saved plot: {out_png}")

    # Optionally, save the 3D plot if enabled
    if args.plot3d and len(cols) >= 3:
        cols3 = cols[:3]
        max3 = maximize[:3]
        out_png3 = os.path.join(outdir, args.name3d)
        plot_3d(
            df,
            cols3,
            max3,
            out_png3,
            legend_n=args.legend_n,
            log_axes=[False, False, False],  # force linear axes
            show_pareto=args.pareto,
            exclude_worst=args.exclude_worst,
        )
        print(f"[INFO] Saved 3D plot to {out_png3}")


if __name__ == "__main__":
    main()
