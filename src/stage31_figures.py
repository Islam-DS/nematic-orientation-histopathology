"""STAGE 31 comparison figure: anatomical criteria for all methods on the held-out GlaS set (seeds as points)."""
import glob, json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, pandas as pd

ROOT = os.path.join(os.path.dirname(__file__), "..")
R = os.path.join(ROOT, "results_v2")
OUT = os.path.join(R, "stage31", "compiled"); os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
df = pd.read_csv(os.path.join(R, "stage30", "compiled", "E1_E3_E6_all_runs.csv"))
rows = []
for f in sorted(glob.glob(os.path.join(R, "stage31", "B2", "seed_*", "evaluation_results.json"))):
    r = json.load(open(f)); m = r["criteria_A_B_C"]["pooled"]["metrics"]
    rows.append({"arm": "B2", "seed": r["seed"], "A_delta": m["A_angular_correspondence"]["glass_delta"],
                 "B_r": m["B_order_magnitude_correlation"]["pearson_r"], "C_delta": m["C_tensor_similarity"]["glass_delta"],
                 "AUROC": r["classification"]["eval_pooled"]["auroc"]})
m = json.load(open(os.path.join(R, "stage31", "B1_structure_tensor", "evaluation_results.json")))["patch"]["pooled"]["metrics"]
rows.append({"arm": "B1", "seed": 0, "A_delta": m["A_angular_correspondence"]["glass_delta"], "B_r": m["B_order_magnitude_correlation"]["pearson_r"],
             "C_delta": m["C_tensor_similarity"]["glass_delta"]})
df = pd.concat([df, pd.DataFrame(rows)], ignore_index=True)
df.to_csv(os.path.join(OUT, "all_methods_runs.csv"), index=False)
order = ["M3", "C1", "C2", "C4", "B1", "A1", "A2", "SEG", "B2", "C3"]
labels = {"M3": "Baseline", "C1": "Abl.:\nscale\nonly", "C2": "Abl.:\nRF only", "C4": "Abl.:\nplain\nCNN", "B1": "Struct.\ntensor",
          "A1": "CNN\n+ aug.\n(80k)", "A2": "CNN\n+ aug.\n(35k)", "SEG": "Seg.,\nthen\nmeasure", "B2": "ResNet\n+ aug.\n(2.8M)", "C3": "Proposed\n(34k)"}
colors = {"M3": "#999999", "C1": "#999999", "C2": "#999999", "C4": "#E69F00", "B1": "#CC79A7", "A1": "#E69F00", "A2": "#E69F00",
          "SEG": "#009E73", "B2": "#56B4E9", "C3": "#0072B2"}
panels = [("A_delta", "Angular correspondence\n(Glass's Δ)", 0.5), ("B_r", "Order-magnitude correlation\n(Pearson r)", 0.30),
          ("C_delta", "Tensor similarity\n(Glass's Δ)", 0.5)]
fig, axes = plt.subplots(1, 3, figsize=(15, 3.9))
for ax, (col, title, thr) in zip(axes, panels):
    for i, arm in enumerate(order):
        v = df[df.arm == arm][col].values
        ax.bar(i, v.mean(), color=colors[arm], alpha=0.85, width=0.65)
        ax.scatter(np.full(len(v), i) + (np.linspace(-0.14, 0.14, len(v)) if len(v) > 1 else 0), v, color="black", s=9, zorder=3)
    ax.axhline(thr, ls="--", color="#D55E00", lw=1.2)
    ax.text(-0.55, thr + 0.015, f"threshold {thr:g}", color="#D55E00", va="bottom", ha="left", fontsize=7.5)
    ax.axhline(0, color="black", lw=0.6)
    ax.set_xticks(range(len(order))); ax.set_xticklabels([labels[a] for a in order], fontsize=6.2)
    ax.set_title(title, fontsize=9.5); ax.set_ylim(min(-0.1, df[col].min() - 0.05), max(1.1, df[col].max() + 0.05))
plt.tight_layout()
for ext in ("png", "pdf"):
    plt.savefig(os.path.join(OUT, f"fig_comparison_all.{ext}"), dpi=600 if ext == "png" else None)
print("ok")
