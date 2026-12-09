"""
STAGE 29 (manuscript revision B): qualitative figure of reference vs predicted gland orientation on
held-out GlaS images. Image selection rule (fixed before plotting, no cherry-picking): within testA,
in sorted image_id order, the first benign and the first malignant image with at least 5 valid glands,
plus the first testB image with at least 5 valid glands.

Per valid gland: reference director from the frozen Stage 4 manifest (phi_cov, S_cov); prediction =
mean predicted (q1, q2) over that gland's pixels from full-image inference (the networks are fully
convolutional), converted to (S, phi). Sticks are drawn at the gland centroid with a fixed length, so
the panel compares orientation only; S values are summarised in the caption/legend.

Usage: python stage29_qualitative_figure.py  [adds Stage 29 C3 seed-42 predictions if that run exists]
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, os.path.dirname(__file__))
from model3_typed_equivariant import Model3TypedEquivariant
from stage29_context_models import Model3LRF

ROOT = os.path.join(os.path.dirname(__file__), "..")
OUT = os.path.join(ROOT, "results_v2", "stage29_context", "qualitative")
GREEN, ORANGE, BLUE = "#009E73", "#E69F00", "#0072B2"


def load_models(device):
    models = []
    m3 = Model3TypedEquivariant(n_classes=2, c1=8, c2=8).to(device).eval()
    m3.load_state_dict(torch.load(os.path.join(ROOT, "results_v2", "model3", "checkpoints", "checkpoint_final.pt"), map_location=device))
    models.append(("Baseline (compact)", m3, 1.0, ORANGE))
    c3 = os.path.join(ROOT, "results_v2", "stage29_context", "C3", "seed_42", "checkpoints", "checkpoint_final.pt")
    if os.path.isfile(c3):
        m = Model3LRF().to(device).eval()
        m.load_state_dict(torch.load(c3, map_location=device))
        models.append(("Proposed (context-matched)", m, 0.5, BLUE))
    return models


@torch.no_grad()
def predict_full(model, rgb, scale, device):
    H, W = rgb.shape[:2]
    img = Image.fromarray(rgb)
    if scale != 1.0:
        img = img.resize((int(round(W * scale)), int(round(H * scale))), Image.BOX)
    x = torch.from_numpy(np.asarray(img).astype(np.float32) / 255.0).permute(2, 0, 1)[None].to(device)
    _, q = model(x)
    q = F.interpolate(q, size=(H, W), mode="bilinear", align_corners=False)[0].cpu().numpy()
    return q  # (2, H, W)


def main():
    os.makedirs(OUT, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    man = pd.read_csv(os.path.join(ROOT, "data_manifests", "glas_manifest_stage3_finalized.csv")).set_index("image_id")
    gl = pd.read_csv(os.path.join(ROOT, "results_v2", "anatomy_targets", "stage4_gland_manifest.csv"))
    gl = gl[gl.validity_category == "valid"]
    counts = gl.groupby("image_id").size()

    def first(split, label=None):
        ids = sorted(i for i in man.index if man.loc[i, "canonical_split"] == split)
        ids = sorted(ids, key=lambda s: int(s.split("_")[1]))
        for i in ids:
            if counts.get(i, 0) >= 5 and (label is None or int(man.loc[i, "grade_label"]) == label):
                return i
    chosen = [first("testA", 0), first("testA", 1), first("testB")]
    models = load_models(device)

    ncol = 1 + len(models)
    fig, axes = plt.subplots(len(chosen), ncol, figsize=(4.2 * ncol, 3.0 * len(chosen)))
    summary = []
    for r, iid in enumerate(chosen):
        rgb = np.array(Image.open(os.path.join(ROOT, man.loc[iid, "image_path"])).convert("RGB"))
        inst = np.array(Image.open(os.path.join(ROOT, man.loc[iid, "mask_path"])))
        H, W = inst.shape
        L = 0.045 * max(H, W)
        preds = [predict_full(m, rgb, s, device) for _, m, s, _ in models]
        g_img = gl[gl.image_id == iid]
        cols = [("Reference (mask-derived)", None, GREEN)] + [(n, p, c) for (n, _, _, c), p in zip(models, preds)]
        for c, (title, pred, color) in enumerate(cols):
            ax = axes[r, c]
            ax.imshow(rgb)
            ax.set_xticks([]); ax.set_yticks([])
            errs, Ss = [], []
            for _, g in g_img.iterrows():
                pix = inst == int(g.gland_id)
                if not pix.any():
                    continue
                yy, xx = np.nonzero(pix)
                cy, cx = yy.mean(), xx.mean()
                if pred is None:
                    phi, S = float(g.phi_cov), float(g.S_cov)
                else:
                    q1, q2 = pred[0][pix].mean(), pred[1][pix].mean()
                    S, phi = float(np.hypot(q1, q2)), float(np.mod(0.5 * np.arctan2(q2, q1), np.pi))
                    d = abs(phi - float(g.phi_cov)) % np.pi
                    errs.append(np.degrees(min(d, np.pi - d)))
                Ss.append(S)
                # image coordinates: x right, y down; phi measured from x axis in pixel (row, col) frame
                dx, dy = 0.5 * L * np.cos(phi), 0.5 * L * np.sin(phi)
                ax.plot([cx - dx, cx + dx], [cy - dy, cy + dy], color="white", lw=4.2, solid_capstyle="round")
                ax.plot([cx - dx, cx + dx], [cy - dy, cy + dy], color=color, lw=2.4, solid_capstyle="round")
            lab = f"median S = {np.median(Ss):.2f}"
            if errs:
                lab += f"; median angle error = {np.median(errs):.0f}°"
            if r == 0:
                ax.set_title(title, fontsize=10)
            ax.set_xlabel(lab, fontsize=8.5)
            summary.append({"image_id": iid, "panel": title, "n_glands": len(Ss), "median_S": float(np.median(Ss)),
                            "median_angle_error_deg": float(np.median(errs)) if errs else None})
        axes[r, 0].set_ylabel(f"{iid} ({'malignant' if int(man.loc[iid, 'grade_label']) else 'benign'})", fontsize=9)
    plt.tight_layout()
    for ext in ("png", "pdf"):
        plt.savefig(os.path.join(OUT, f"qualitative_orientation.{ext}"), dpi=650 if ext == "png" else None)
    pd.DataFrame(summary).to_csv(os.path.join(OUT, "qualitative_summary.csv"), index=False)
    print(pd.DataFrame(summary).to_string())


if __name__ == "__main__":
    main()
