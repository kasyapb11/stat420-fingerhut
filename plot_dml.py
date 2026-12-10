"""Figures for the DML results written by DML.py.

Reads dml_results.csv, dml_runs.csv and dml_propensity.parquet and writes
figures/dml_forest.png, figures/dml_runs.png and figures/dml_propensity.png.

Run from the project folder after DML.py:  python plot_dml.py
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ---- Style -----------------------------------------------------------------
INK, INK2 = "#191919", "#666666"          # primary / secondary text
GRID, AXIS = "#e7e7e7", "#c2c2c2"         # hairline grid / baseline
FULL, TRIM = "#257de0", "#f47230"         # categorical slots 1 and 2
MARK = {"full": ("o", FULL), "trimmed": ("D", TRIM)}   # shape backs up color

plt.rcParams.update({
    "font.family": ["Segoe UI", "DejaVu Sans"],
    "font.size": 10,
    "text.color": INK,
    "axes.labelcolor": INK2,
    "axes.edgecolor": AXIS,
    "axes.linewidth": 1,
    "xtick.color": INK2,
    "ytick.color": INK2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 150,
    "savefig.bbox": "tight",
    "savefig.facecolor": "white",
})

OUT = Path("figures")
OUT.mkdir(exist_ok=True)

LABELS = {
    "all": "All accounts",
    "ever_cart = 0": "Never added to cart",
    "ever_cart = 1": "Added to cart",
    "active_jan = 0": "Inactive in Jan 2022",
    "active_jan = 1": "Active in Jan 2022",
    "multi_account = 0": "Single account",
    "multi_account = 1": "Multiple accounts",
}
SAMPLE_NAME = {"full": "Full sample",
               "trimmed": "Trimmed sample (0.05 ≤ propensity ≤ 0.95)"}

res = pd.read_csv("dml_results.csv")
runs = pd.read_csv("dml_runs.csv")
prop = pd.read_parquet("dml_propensity.parquet")
n_runs = runs["run"].nunique()
for df in (res, runs):
    for col in ["ate", "se", "ci_low", "ci_high"]:
        if col in df:
            df[col] = 100 * df[col]   # percentage points


def title(ax, text, sub):
    ax.set_title(text, loc="left", fontsize=13, fontweight="semibold", color=INK, pad=26)
    ax.text(0, 1.02, sub, transform=ax.transAxes, fontsize=9.5, color=INK2, va="bottom")


# ---- 1. Forest plot: ATE and 95% CI by subgroup, full vs trimmed -----------
groups = list(LABELS)
fig, ax = plt.subplots(figsize=(8, 5.2))
y = np.arange(len(groups))[::-1].astype(float)
offset = {"full": 0.17, "trimmed": -0.17}

ax.axvline(0, color=INK2, lw=1, zorder=1)
for sample, (marker, color) in MARK.items():
    d = res[res["sample"] == sample].set_index("group").loc[groups]
    yy = y + offset[sample]
    ax.hlines(yy, d["ci_low"], d["ci_high"], color=color, lw=2, capstyle="round", zorder=2)
    ax.scatter(d["ate"], yy, s=55, marker=marker, color=color, edgecolor="white",
               linewidth=2, zorder=3, label=SAMPLE_NAME[sample])
    # direct label on the headline row only
    a = d.loc["all"]
    ax.annotate(f"{a['ate']:+.2f} [{a['ci_low']:+.2f}, {a['ci_high']:+.2f}]",
                (a["ci_high"], yy[0]), xytext=(6, 0), textcoords="offset points",
                va="center", fontsize=8.5, color=INK)

ax.axhline(y[0] - 0.5, color=GRID, lw=1)           # separate overall from subgroups
ax.set_yticks(y, [LABELS[g] for g in groups])
ax.tick_params(axis="y", length=0, labelcolor=INK)
ax.spines["left"].set_visible(False)
ax.grid(axis="x", color=GRID, lw=1)
ax.set_axisbelow(True)
ax.set_xlabel("Effect on 90-day ship rate (percentage points)")
ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.13), ncol=2,
          frameon=False, fontsize=9)
title(ax, "The Jan 31 blast did not increase purchases",
      f"Cross-fitted AIPW (DML), median of {n_runs} runs, 95% CI. "
      "Subgroup CIs not adjusted for multiple comparisons.")
fig.savefig(OUT / "dml_forest.png")
plt.close(fig)

# ---- 2. Run-to-run stability of the overall estimate ------------------------
fig, ax = plt.subplots(figsize=(8, 2.8))
rows = {"full": 1.0, "trimmed": 0.0}
ax.axvline(0, color=INK2, lw=1, zorder=1)
for sample, (marker, color) in MARK.items():
    r = runs[(runs["sample"] == sample) & (runs["group"] == "all")]
    m = res[(res["sample"] == sample) & (res["group"] == "all")].iloc[0]
    yy = rows[sample]
    ax.hlines(yy, m["ci_low"], m["ci_high"], color=color, lw=2, alpha=0.35, zorder=2)
    ax.scatter(r["ate"], np.full(len(r), yy), s=55, marker=marker, color=color,
               edgecolor="white", linewidth=2, zorder=3, label=SAMPLE_NAME[sample])
    ax.vlines(m["ate"], yy - 0.22, yy + 0.22, color=INK, lw=2, zorder=4)
    ax.annotate(f"median {m['ate']:+.2f}", (m["ate"], yy + 0.22), xytext=(0, 3),
                textcoords="offset points", ha="center", va="bottom", fontsize=8.5)

ax.set_yticks(list(rows.values()), ["Full sample", "Trimmed sample"])
ax.set_ylim(-0.6, 1.7)
ax.tick_params(axis="y", length=0, labelcolor=INK)
ax.spines["left"].set_visible(False)
ax.grid(axis="x", color=GRID, lw=1)
ax.set_axisbelow(True)
ax.set_xlabel("Overall effect on 90-day ship rate (percentage points)")
title(ax, "Estimates are stable across fold splits",
      f"Dots: overall ATE from each of {n_runs} DML runs. "
      "Black tick: median. Faded bar: median-aggregated 95% CI.")
fig.savefig(OUT / "dml_runs.png")
plt.close(fig)

# ---- 3. Propensity overlap ----------------------------------------------------
bins = np.linspace(0, 1, 41)
fig, axes = plt.subplots(2, 1, figsize=(8, 5.6), sharex=True,
                         gridspec_kw={"hspace": 0.45})
panels = [(1, "Received the blast", FULL), (0, "Did not receive the blast", TRIM)]
for ax, (x, name, color) in zip(axes, panels):
    p = prop.loc[prop["got_blast"] == x, "pi"]
    w = np.full(len(p), 100 / len(p))               # bar heights = % of group
    ax.hist(p, bins=bins, weights=w, color=color, rwidth=0.85, zorder=2)
    ax.axvspan(0.05, 0.95, color=GRID, alpha=0.35, zorder=0, lw=0)
    for b in (0.05, 0.95):
        ax.axvline(b, color=INK2, lw=1, zorder=3)
    ax.grid(axis="y", color=GRID, lw=1)
    ax.set_axisbelow(True)
    ax.set_ylabel("% of group")
    ax.set_title(f"{name}  (n = {len(p):,})", loc="left", fontsize=10,
                 fontweight="semibold", color=INK, pad=6)
    ax.set_title(f"{(p > 0.99).mean():.0%} above 0.99, "
                 f"{p.between(0.05, 0.95).mean():.0%} inside the trimmed range",
                 loc="right", fontsize=9, color=INK2, pad=6)
axes[1].set_xlabel("Estimated propensity of receiving the blast")
axes[1].set_xticks([0, 0.05, 0.2, 0.4, 0.6, 0.8, 0.95, 1],
                   ["0", "0.05", "0.2", "0.4", "0.6", "0.8", "0.95", "1"])
fig.text(0.125, 1.0, "Most recipients had a near-certain chance of being selected",
         fontsize=13, fontweight="semibold", color=INK, va="bottom")
fig.text(0.125, 0.975, "Cross-fitted propensity scores (mean over DML runs). "
         "Accounts outside the shaded 0.05–0.95 band are dropped in the trimmed analysis.",
         fontsize=9.5, color=INK2, va="bottom")
fig.savefig(OUT / "dml_propensity.png")
plt.close(fig)

print("Wrote", ", ".join(str(p) for p in sorted(OUT.glob("dml_*.png"))))
