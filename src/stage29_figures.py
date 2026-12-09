"""STAGE 29 manuscript figures: (1) anatomical criteria by arm (seeds as points, thresholds dashed);
(2) grid-parity rotation test for the frozen Model 3 (128 px vs centred 125 px)."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = os.path.join(os.path.dirname(__file__), "..")
S29 = os.path.join(ROOT, "results_v2", "stage29_context")
OUT = os.path.join(S29, "figures")
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})

df = pd.read_csv(os.path.join(S29, "stage29_all_runs.csv"))
df = df[df.seed.isin([42, 11, 22])]
order = ["M3", "C1", "C2", "C4", "C3"]
labels = {"M3": "Baseline\n(small RF,\nscale 1)", "C1": "Ablation:\nscale only", "C2": "Ablation:\nRF only",
          "C4": "Ablation:\nno equi-\nvariance", "C3": "Proposed\n(large RF,\nscale 0.5)"}
colors = {"M3": "#999999", "C1": "#999999", "C2": "#999999", "C4": "#E69F00", "C3": "#0072B2"}
panels = [("A_delta", "Angular correspondence\n(Glass's Δ)", 0.5), ("B_r", "Order-magnitude correlation\n(Pearson r)", 0.30),
          ("C_delta", "Tensor similarity\n(Glass's Δ)", 0.5)]
fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
for ax, (col, title, thr) in zip(axes, panels):
    for i, arm in enumerate(order):
        v = df[df.arm == arm][col].values
        ax.bar(i, v.mean(), color=colors[arm], alpha=0.85, width=0.65)
        ax.scatter(np.full(len(v), i) + np.linspace(-0.12, 0.12, len(v)), v, color="black", s=12, zorder=3)
    ax.axhline(thr, ls="--", color="#D55E00", lw=1.2)
    ax.text(-0.55, thr + 0.015, f"threshold {thr:g}", color="#D55E00", va="bottom", ha="left", fontsize=7.5)
    ax.axhline(0, color="black", lw=0.6)
    ax.set_xticks(range(len(order))); ax.set_xticklabels([labels[a] for a in order], fontsize=7)
    ax.set_title(title, fontsize=9.5)
    ax.set_ylim(min(-0.1, df[col].min() - 0.05), 1.05)
plt.tight_layout()
for ext in ("png", "pdf"):
    plt.savefig(os.path.join(OUT, f"fig_arms.{ext}"), dpi=650 if ext == "png" else None)
plt.close()

par = json.load(open(os.path.join(S29, "P_parity", "parity_criterion_D.json")))
angles = [r["angle_deg"] for r in par["128px"]["per_angle"][1:]]
e128 = [r["model_error_mean"] for r in par["128px"]["per_angle"][1:]]
e125 = [r["model_error_mean"] for r in par["125px"]["per_angle"][1:]]
thr = [r["frozen_local_threshold"] for r in par["128px"]["per_angle"][1:]]
x = np.arange(len(angles))
fig, ax = plt.subplots(figsize=(7.2, 3.0))
ax.bar(x - 0.2, e128, 0.4, color="#999999", label="128 px input (as in the original evaluation)")
ax.bar(x + 0.2, e125, 0.4, color="#0072B2", label="125 px input (centred sampling grid)")
ax.scatter(x, thr, marker="_", s=260, color="#D55E00", label="frozen threshold", zorder=3)
ax.set_xticks(x); ax.set_xticklabels([f"{a}°" for a in angles])
ax.set_ylabel("Normalized rotation error"); ax.set_xlabel("Rotation angle")
i90 = angles.index(90)
ax.annotate(f"{e125[i90]:.4f}", (x[i90] + 0.2, e125[i90]), xytext=(0, 14), textcoords="offset points", ha="center", fontsize=8,
            arrowprops=dict(arrowstyle="-", lw=0.6))
ax.legend(fontsize=7.5, frameon=False, loc="upper left", ncol=1)
ax.set_ylim(0, 1.55)
plt.tight_layout()
for ext in ("png", "pdf"):
    plt.savefig(os.path.join(OUT, f"fig_parity.{ext}"), dpi=650 if ext == "png" else None)
print("ok")
