# -*- coding: utf-8 -*-
"""Generate the four manuscript figures from the study CSV dataset."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BASE = Path("/Users/irohwg/Downloads/Python-INSPIRE_reproducibility")
DATA = BASE / "data/cbro2_cpb/研究用CSV数据集"
OUT = BASE / "output/bmc_mrm/figures"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}")
    plt.close(fig)
    print("WROTE", name)


# Figure 1: cohort flow
fig, ax = plt.subplots(figsize=(7.0, 4.6))
ax.axis("off")
steps = [
    (0.80, "2512 eligible CTS adult CPB operations"),
    (0.60, "2511 with computable MAP exposure\n(excluded 1 with no valid MAP reading)"),
    (0.40, "2440 with determinable 7-day AKI\n(excluded 71 with undeterminable AKI)"),
    (0.20, "2439 validation set\n(excluded 1 missing minimum temperature)"),
]
for y, text in steps:
    ax.text(0.5, y, text, ha="center", va="center", fontsize=9,
            bbox=dict(boxstyle="round,pad=0.5", facecolor="#f5f5f5", edgecolor="#555555"))
for y in (0.70, 0.50, 0.30):
    ax.annotate("", xy=(0.5, y - 0.055), xytext=(0.5, y + 0.055),
                arrowprops=dict(arrowstyle="->", color="#333333", lw=1.2))
ax.set_xlim(0, 1)
ax.set_ylim(0.05, 0.95)
ax.set_title("Cohort flow", fontweight="bold")
save(fig, "figure1_cohort_flow")

# Figure 2: MAP value spectrum
mapdf = pd.read_csv(DATA / "04_CPB窗内MAP读数明细.csv")
vals = mapdf["art_mbp"].dropna().astype(int)
counts = vals.value_counts().sort_index()
fig, ax = plt.subplots(figsize=(7.0, 3.8))
colors = ["#c62828" if v in (6, 52) else "#607d8b" for v in counts.index]
ax.bar(counts.index, counts.values, color=colors, width=1.6)
ax.set_yscale("log")
ax.set_xlim(0, 100)
ax.set_xlabel("MAP value inside CPB window (mmHg)")
ax.set_ylabel("Number of readings (log scale)")
ax.set_title("Reading-level value spectrum")
ax.annotate("6 mmHg\nn=1552", xy=(6, counts.get(6, 0)), xytext=(14, 500),
            arrowprops=dict(arrowstyle="->", color="#c62828"), color="#c62828", fontsize=8)
ax.annotate("52 mmHg\nn=28664", xy=(52, counts.get(52, 0)), xytext=(72, 22000),
            arrowprops=dict(arrowstyle="->", color="#c62828"), color="#c62828", fontsize=8,
            bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="none", alpha=0.85))
save(fig, "figure2_map_value_spectrum")

# Figure 3: TWA versus below55
master = pd.read_csv(DATA / "01_主分析表_手术级.csv")
sub = master[["art_mbp_twa_cpb", "map_below55_duration"]].dropna()
x = sub["art_mbp_twa_cpb"].to_numpy()
y = sub["map_below55_duration"].to_numpy()
fig, ax = plt.subplots(figsize=(5.4, 4.6))
ax.scatter(x, y, s=6, alpha=0.18, color="#37474f", edgecolors="none")
qx = np.quantile(x, [0.25, 0.5, 0.75])
qy = np.quantile(y, [0.25, 0.5, 0.75])
for v in qx:
    ax.axvline(v, color="#90a4ae", lw=0.7, ls="--")
for v in qy:
    ax.axhline(v, color="#90a4ae", lw=0.7, ls="--")
ax.set_xlabel("MAP time-weighted average (mmHg)")
ax.set_ylabel("Cumulative time below 55 mmHg (min)")
ax.set_title("TWA versus below55 (n=%d)" % len(sub))
save(fig, "figure3_twa_vs_below55")

# Figure 4: AUDIT framework
fig, ax = plt.subplots(figsize=(7.2, 4.2))
ax.axis("off")
boxes = [
    (0.09, "A\nAnchor"),
    (0.27, "U\nUncover"),
    (0.45, "D\nDiscriminate"),
    (0.63, "I\nInterrogate"),
    (0.81, "T\nTriangulate"),
]
for x0, text in boxes:
    ax.add_patch(plt.Rectangle((x0, 0.58), 0.13, 0.18, facecolor="#eceff1", edgecolor="#37474f"))
    ax.text(x0 + 0.065, 0.67, text, ha="center", va="center", fontsize=9)
for x0 in (0.22, 0.40, 0.58, 0.76):
    ax.annotate("", xy=(x0 + 0.045, 0.67), xytext=(x0, 0.67),
                arrowprops=dict(arrowstyle="->", color="#37474f", lw=1.2))
for i, (x0, _) in enumerate(boxes, start=1):
    ax.text(x0 + 0.065, 0.50, "E%d" % i, ha="center", va="center", fontsize=8, color="#455a64")
ax.text(0.5, 0.37, "L0 collapsed   |   L1 artefact-dependent   |   L2 usable but not interchangeable   |   L3 robust",
        ha="center", va="center", fontsize=9)
ax.text(0.5, 0.24, "52 mmHg case: below55 = L0-L1 ; TWA = L2", ha="center", va="center",
        fontsize=9, color="#c62828", fontweight="bold")
ax.set_xlim(0, 1)
ax.set_ylim(0.10, 0.90)
ax.set_title("AUDIT framework and conclusion grades", fontweight="bold")
save(fig, "figure4_audit_framework")

print("Done. Figures in", OUT)
