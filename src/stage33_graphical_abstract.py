"""
Graphical abstract for the Journal of Microscopy submission (all numbers are the published manuscript values).
(1) Problem and fix on a real GlaS image (train_45): input footprint of the theoretical receptive field of the
    compact network (21 native px) and of the context-matched network (109 half-scale px = 218 native px),
    centred on a valid gland. (2) Angular agreement with the mask-derived reference (Glass's Delta, held-out GlaS).
(3) Rotation consistency: median change of the predicted orientation when a patch is rotated by exactly 90 deg.
Writes jmicrosc_manuscript/graphical_abstract.png (300 dpi) and .pdf.
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle
from PIL import Image

ROOT = os.path.join(os.path.dirname(__file__), "..")
OUT = os.path.join(ROOT, "jmicrosc_manuscript")
IID = "train_45"
man = pd.read_csv(os.path.join(ROOT, "data_manifests", "glas_manifest_stage3_finalized.csv")).set_index("image_id")
glands = pd.read_csv(os.path.join(ROOT, "results_v2", "anatomy_targets", "stage4_gland_manifest.csv"))
glands = glands[(glands.image_id == IID) & (glands.validity_category == "valid")].set_index("gland_id")
rgb = np.array(Image.open(os.path.join(ROOT, man.loc[IID, "image_path"])).convert("RGB"))
lab = np.array(Image.open(os.path.join(ROOT, man.loc[IID, "mask_path"])))
H, W = lab.shape

BLUE, VERM, GREY, SKY, ORANGE = "#0072B2", "#D55E00", "#777777", "#56B4E9", "#E69F00"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.linewidth": 0.6})
fig = plt.figure(figsize=(11, 3.9), dpi=300)
POS = [[0.01, 0.12, 0.33, 0.62], [0.43, 0.17, 0.20, 0.57], [0.80, 0.17, 0.18, 0.57]]  # manual axes boxes

# (1) receptive-field footprints on a real gland
a = fig.add_axes(POS[0])
a.imshow(rgb); a.set_xticks([]); a.set_yticks([])
inner = [(g, np.argwhere(lab == g)) for g in glands.index]
inner = [(g, p) for g, p in inner if 115 < p[:, 1].mean() < W - 115 and 115 < p[:, 0].mean() < H - 115]
g0, pts = max(inner, key=lambda t: len(t[1]))
cy, cx = pts.mean(0)
a.contour(lab == g0, levels=[0.5], colors="white", linewidths=1.2)
for size, col, txt, dy in [(21, VERM, "compact network: 21 px", -1), (218, BLUE, "context-matched: 218 px", 1)]:
    a.add_patch(Rectangle((cx - size / 2, cy - size / 2), size, size, fill=False, ec=col, lw=1.8))
a.text(0.02, 0.03, "compact network sees 21 px", color=VERM, transform=a.transAxes, fontsize=8, weight="bold",
       bbox=dict(fc="white", ec="none", alpha=0.85, pad=1.5))
a.text(0.02, 0.13, "context-matched network sees 218 px", color=BLUE, transform=a.transAxes, fontsize=8, weight="bold",
       bbox=dict(fc="white", ec="none", alpha=0.85, pad=1.5))
a.set_title("Receptive field vs. gland size\n(median gland 180 px)", fontsize=9.5, loc="left")

# (2) angular agreement with the reference
b = fig.add_axes(POS[1])
names = ["Compact\nequivariant", "Context-\nmatched\nequivariant", "ResNet-18\n(pretrained)"]
vals = [0.05, 0.94, 0.95]
b.bar(range(3), vals, color=[VERM, BLUE, SKY], width=0.65)
for i, v in enumerate(vals):
    b.text(i, v + 0.03, f"{v:.2f}", ha="center", fontsize=8.5)
b.set_xticks(range(3)); b.set_xticklabels(names, fontsize=7.5); b.set_ylim(0, 1.15)
b.set_ylabel("Angular agreement (Glass's $\\Delta$)", fontsize=8)
b.spines[["top", "right"]].set_visible(False)
b.set_title("Context decides accuracy\n(held-out GlaS, 5 seeds)", fontsize=9.5, loc="left")

# (3) rotation consistency (log scale)
c = fig.add_axes(POS[2])
labels = ["Plain CNN + aug.\n(2 sizes)", "ResNet-18", "Equivariant,\n128 px input", "Equivariant,\ncentred 121 px"]
vals = [40.0, 10.2, 2.7, 0.006]
txt = ["35-45°", "10.2°", "2.7°", "0.006°"]
cols = [ORANGE, SKY, BLUE, BLUE]
c.barh(range(4)[::-1], vals, color=cols, height=0.6)
for i, (v, t) in enumerate(zip(vals, txt)):
    c.text(v * 1.4, 3 - i, t, va="center", fontsize=8.5)
c.set_xscale("log"); c.set_xlim(0.002, 400)
c.set_yticks(range(4)[::-1]); c.set_yticklabels(labels, fontsize=7.5)
c.set_xlabel("Median change of predicted orientation\nafter a 90° rotation (degrees, log scale)", fontsize=8)
c.spines[["top", "right"]].set_visible(False)
c.set_title("Equivariance adds rotation\nconsistency (80x fewer\nparameters than ResNet)", fontsize=9.5, loc="right")

fig.suptitle("Learning gland orientation in H&E microscopy: match the receptive field to the anatomy,\n"
             "then verify symmetry at the input size used", fontsize=10.5, weight="bold", x=0.01, ha="left", y=0.985)
fig.savefig(os.path.join(OUT, "graphical_abstract.png"), dpi=300)
fig.savefig(os.path.join(OUT, "graphical_abstract.pdf"))
print("gland", g0, "centre", round(cx), round(cy))
