"""
Figure 1 (bottom) from real data: reference construction on GlaS training image train_45 (chosen among training images with 5-10 valid glands for complete annotation).
(a) H&E image; (b) gland instances from the annotation, coloured by validity; (c) principal axis of each
valid gland (eigenvector of the pixel-coordinate covariance, length = major-axis extent 4*sqrt(lambda1))
and the angle theta; (d) the stored reference field (q1, q2): colour = theta (cyclic), opacity = S, with
director sticks. Writes revised_manuscript/figures/fig_targets_real.pdf/.png.
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import hsv_to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Arc
from PIL import Image
from scipy import ndimage

ROOT = os.path.join(os.path.dirname(__file__), "..")
IID = sys.argv[1] if len(sys.argv) > 1 else "train_45"  # completely annotated; train_20 has unannotated crypts
FIG = os.path.join(ROOT, "revised_manuscript", "figures")

man = pd.read_csv(os.path.join(ROOT, "data_manifests", "glas_manifest_stage3_finalized.csv")).set_index("image_id")
glands = pd.read_csv(os.path.join(ROOT, "results_v2", "anatomy_targets", "stage4_gland_manifest.csv"))
glands = glands[glands.image_id == IID].set_index("gland_id")
rgb = np.array(Image.open(os.path.join(ROOT, man.loc[IID, "image_path"])).convert("RGB"))
lab = np.array(Image.open(os.path.join(ROOT, man.loc[IID, "mask_path"])))
fld = np.load(os.path.join(ROOT, "results_v2", "anatomy_targets", "stage4_fields", f"{IID}.npz"))
q1, q2, valid = fld["q1"], fld["q2"], fld["valid"].astype(bool)
H, W = lab.shape

VALID_C = "#2a7f62"; BORDER_C = "#b9b9b9"; ISO_C = "#d08c2e"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.linewidth": 0.6})
fig, ax = plt.subplots(1, 4, figsize=(7.2, 1.75), dpi=300)
for a in ax:
    a.set_xticks([]); a.set_yticks([]); a.set_xlim(0, W); a.set_ylim(H, 0)

# (a) H&E
ax[0].imshow(rgb); ax[0].set_title("(a) H&E image", loc="left", fontsize=8)

# (b) instances by validity
canvas = np.ones((H, W, 3))
for gid, row in glands.iterrows():
    m = lab == gid
    c = {"valid": VALID_C, "excluded_near_isotropic": ISO_C}.get(row.validity_category, BORDER_C)
    canvas[m] = matplotlib.colors.to_rgb(c)
ax[1].imshow(canvas)
for gid in glands.index:
    ax[1].contour(lab == gid, levels=[0.5], colors="white", linewidths=0.3)
ax[1].set_title("(b) gland instances", loc="left", fontsize=8)
cats = set(glands.validity_category)
handles = [Patch(color=VALID_C, label="valid gland")]
if "excluded_near_isotropic" in cats:
    handles.append(Patch(color=ISO_C, label="excluded: near-isotropic (S < 0.15)"))
if cats - {"valid", "excluded_near_isotropic"}:
    handles.append(Patch(color=BORDER_C, label="excluded: cut by the image border or too small"))
fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.255, -0.02), ncol=len(handles), fontsize=5.5,
           frameon=False, handlelength=1, columnspacing=1.2)

# (c) principal axes from the mask covariance (image coordinates: x right, y down)
ax[2].imshow(rgb, alpha=0.45)
axes = {}
for gid, row in glands.iterrows():
    if row.validity_category != "valid":
        continue
    ys, xs = np.nonzero(lab == gid)
    cx, cy = xs.mean(), ys.mean()
    cov = np.cov(np.stack([xs - cx, ys - cy]))
    w, v = np.linalg.eigh(cov)
    d = v[:, 1]; L = 2 * np.sqrt(w[1])  # half of the 4*sqrt(lambda1) extent
    axes[gid] = (cx, cy, d, L)
    ax[2].contour(lab == gid, levels=[0.5], colors=VALID_C, linewidths=0.5)
    ax[2].plot([cx - L * d[0], cx + L * d[0]], [cy - L * d[1], cy + L * d[1]], color="black", lw=1.0, solid_capstyle="butt")
# angle annotation on the largest valid gland (theta measured from the horizontal, mod 180 deg)
inner = {g: a for g, a in axes.items() if min(a[0], W - a[0], a[1], H - a[1]) > 1.3 * a[3]} or axes
g0 = max(inner, key=lambda g: inner[g][3]); cx, cy, d, L = axes[g0]
# theta as stored in the reference field: angle from the +x axis towards +y (image rows), modulo 180 deg;
# with the image y axis pointing down, matplotlib arcs in data coordinates follow the same convention
th = np.degrees(np.mod(np.arctan2(d[1], d[0]), np.pi))
ax[2].plot([cx, cx + 0.9 * L], [cy, cy], color="black", lw=0.6, ls="--")
ax[2].add_patch(Arc((cx, cy), 0.9 * L, 0.9 * L, angle=0, theta1=0, theta2=th, color="black", lw=0.6))
mid = np.radians(th / 2)
ax[2].text(cx + 0.62 * L * np.cos(mid), cy + 0.62 * L * np.sin(mid), r"$\theta$", fontsize=8, ha="left", va="center")
ax[2].set_title(r"(c) principal axis, $\theta$", loc="left", fontsize=8)

# (d) stored reference field: hue = theta (period 180 deg), opacity = S
S = np.hypot(q1, q2); phi = np.mod(0.5 * np.arctan2(q2, q1), np.pi)
hsv = np.stack([phi / np.pi, np.full_like(phi, 0.65), np.full_like(phi, 0.85)], -1)
img = np.ones((H, W, 4)); img[..., :3] = hsv_to_rgb(hsv); img[..., 3] = np.where(valid, np.clip(0.35 + 0.65 * S / 0.8, 0.35, 1), 0)
ax[3].imshow(np.ones((H, W, 3))); ax[3].imshow(img)
for gid, (cx, cy, d, L) in axes.items():
    ix, iy = int(round(cx)), int(round(cy))
    if not valid[iy, ix]:
        continue
    p = phi[iy, ix]; s = S[iy, ix]
    # direction implied by the stored field, drawn in the same image coordinates as panel (c)
    dd = np.array([np.cos(p), np.sin(p)])
    if abs(dd @ d) < abs(np.array([np.cos(p), -np.sin(p)]) @ d):
        dd = np.array([np.cos(p), -np.sin(p)])
    l = 55 * s / 0.8 + 10
    ax[3].plot([cx - l * dd[0], cx + l * dd[0]], [cy - l * dd[1], cy + l * dd[1]], color="black", lw=1.0)
ax[3].set_title(r"(d) reference field $Q_{\mathrm{anat}}$", loc="left", fontsize=8)
# compact hue key for theta
k = fig.add_axes([0.905, 0.12, 0.012, 0.62])
k.imshow(hsv_to_rgb(np.stack([np.linspace(1, 0, 100)[:, None], np.full((100, 1), 0.65), np.full((100, 1), 0.85)], -1)), aspect="auto")
k.set_xticks([]); k.set_yticks([0, 50, 99]); k.set_yticklabels(["180°", "90°", "0°"], fontsize=5); k.yaxis.tick_right()
k.set_title(r"$\theta$", fontsize=6, pad=2)
fig.subplots_adjust(left=0.005, right=0.895, bottom=0.12, top=0.86, wspace=0.04)
os.makedirs(FIG, exist_ok=True)
name = "fig_targets_real" if len(sys.argv) < 3 else f"cand_{IID}"
fig.savefig(os.path.join(FIG, name + ".pdf")); fig.savefig(os.path.join(FIG, name + ".png"), dpi=200)

# consistency report: field orientation at each valid centroid vs the covariance axis
err = []
for gid, (cx, cy, d, L) in axes.items():
    ix, iy = int(round(cx)), int(round(cy))
    if valid[iy, ix]:
        p = phi[iy, ix]
        e = [np.degrees(np.arccos(min(1, abs(np.array([np.cos(p), sgn * np.sin(p)]) @ d)))) for sgn in (1, -1)]
        err.append(e)
print("axis vs field angle error (deg) [y-down, y-up]:", np.round(np.array(err).max(0), 2), "n", len(err))
