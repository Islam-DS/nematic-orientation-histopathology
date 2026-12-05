"""STAGE 30 manuscript figures from results_v2/stage30/compiled (run stage30_compile.py first):
(1) fig_comparison: anatomical criteria, 5 seeds (3 for segmentation), baseline, ablations, augmented CNNs,
    segmentation pipeline and the proposed model; (2) fig_rf_sweep: criteria versus receptive field."""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = os.path.join(os.path.dirname(__file__), "..")
C = os.path.join(ROOT, "results_v2", "stage30", "compiled")
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
panels = [("A_delta", "Angular correspondence\n(Glass's Δ)", 0.5), ("B_r", "Order-magnitude correlation\n(Pearson r)", 0.30),
          ("C_delta", "Tensor similarity\n(Glass's Δ)", 0.5)]

df = pd.read_csv(os.path.join(C, "E1_E3_E6_all_runs.csv"))
order = ["M3", "C1", "C2", "C4", "A1", "A2", "SEG", "C3"]
labels = {"M3": "Baseline", "C1": "Abl.:\nscale\nonly", "C2": "Abl.:\nRF only", "C4": "Abl.:\nplain\nCNN",
          "A1": "Plain CNN\n+ aug.", "A2": "Plain CNN\n+ aug.\n(35k)", "SEG": "Segment\nthen\nmeasure", "C3": "Proposed"}
colors = {"M3": "#999999", "C1": "#999999", "C2": "#999999", "C4": "#E69F00", "A1": "#E69F00", "A2": "#E69F00",
          "SEG": "#009E73", "C3": "#0072B2"}
fig, axes = plt.subplots(1, 3, figsize=(13, 3.9))
for ax, (col, title, thr) in zip(axes, panels):
    for i, arm in enumerate(order):
        v = df[df.arm == arm][col].values
        ax.bar(i, v.mean(), color=colors[arm], alpha=0.85, width=0.65)
        ax.scatter(np.full(len(v), i) + np.linspace(-0.14, 0.14, len(v)), v, color="black", s=10, zorder=3)
    ax.axhline(thr, ls="--", color="#D55E00", lw=1.2)
    ax.text(-0.55, thr + 0.015, f"threshold {thr:g}", color="#D55E00", va="bottom", ha="left", fontsize=7.5)
    ax.axhline(0, color="black", lw=0.6)
    ax.set_xticks(range(len(order))); ax.set_xticklabels([labels[a] for a in order], fontsize=6.6)
    ax.set_title(title, fontsize=9.5)
    ax.set_ylim(min(-0.1, df[col].min() - 0.05), max(1.1, df[col].max() + 0.05))
plt.tight_layout()
for ext in ("png", "pdf"):
    plt.savefig(os.path.join(C, f"fig_comparison.{ext}"), dpi=600 if ext == "png" else None)
plt.close()

rf = pd.read_csv(os.path.join(C, "E5_rf_sweep.csv"))
s = rf.groupby(["n_pools", "rf_native_px"]).agg(A=("A_delta", "mean"), Asd=("A_delta", "std"), B=("B_r", "mean"), Bsd=("B_r", "std"),
                                                 C=("C_delta", "mean"), Csd=("C_delta", "std")).reset_index()
fig, axes = plt.subplots(1, 3, figsize=(11, 3.1))
for ax, (col, title, thr), k in zip(axes, panels, ("A", "B", "C")):
    ax.axvline(180, color="#009E73", lw=1.2, ls=":")
    ax.text(186, 0.03, "median gland\nlength (180)", ha="left", va="bottom", fontsize=6.5, color="#006B4E")
    ax.scatter(rf.rf_native_px * np.exp(np.random.default_rng(0).uniform(-0.04, 0.04, len(rf))), rf[col], color="0.5", s=10, zorder=2)
    ax.errorbar(s.rf_native_px, s[k], yerr=s[k + "sd"], color="#0072B2", marker="o", capsize=3, zorder=3)
    for _, r in s.iterrows():
        ax.annotate(f"{int(r.n_pools)} pool" + ("s" if r.n_pools > 1 else ""), (r.rf_native_px, r[k]), textcoords="offset points",
                    xytext=(6, 6), fontsize=6.8)
    ax.axhline(thr, ls="--", color="#D55E00", lw=1.1)
    ax.set_xscale("log", base=2); ax.set_xticks(s.rf_native_px); ax.set_xticklabels([str(int(v)) for v in s.rf_native_px])
    ax.minorticks_off()
    ax.set_xlabel("Receptive field (native px)"); ax.set_title(title, fontsize=9.5); ax.set_ylim(0, 1.05)
plt.tight_layout()
for ext in ("png", "pdf"):
    plt.savefig(os.path.join(C, f"fig_rf_sweep.{ext}"), dpi=600 if ext == "png" else None)
print("ok")
