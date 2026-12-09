"""
STAGE 29: external CRAG evaluation of the large-context model (arm C3). Same computation as the Stage 17
image-level procedure (stage17_crag_evaluate.run_anatomy_image_level: per-patch masked mean of (q1,q2)
over valid cells at the model's output resolution, with the target downsampled by
model3_loss.downsample_target_for_loss; plain per-image mean of patch vectors; Stage 11
compute_full_metrics on the pooled image-level (S, phi) with seed=3), and the Stage 11 patch-level metric,
but streamed one image at a time to fit in memory. Inputs: CRAG images and the frozen Stage 17 CRAG
reference fields downsampled exactly as stage29_build_scaled_cache (scale 0.5, area-resized image,
every 2nd field pixel, 128 px patches, stride 48, 10% valid rule). Frozen checkpoints only.
"""
import json
import os
import sys

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(__file__))
from model3_loss import downsample_target_for_loss
from stage11_geometric_validation import compute_full_metrics
from stage29_context_models import Model3LRF
from phase2_calibration import MIN_VALID_FRACTION_FOR_PATCH

ROOT = os.path.join(os.path.dirname(__file__), "..")
CRAG_IMG = os.path.join(ROOT, "data", "CRAG", "OpenDataLab___CRAG", "raw", "CRAG", "extracted", "CRAG")
FIELDS = os.path.join(ROOT, "results_v2", "validation", "stage17_crag", "targets", "dense_fields")
OUT = os.path.join(ROOT, "results_v2", "stage29_context", "crag_C3")
PATCH, SCALE = 128, 0.5


def image_patches(split, iid):
    folder = "train" if split == "train" else "valid"
    k, stride = int(round(1 / SCALE)), int(round(96 * SCALE))
    f = np.load(os.path.join(FIELDS, iid + ".npz"))
    q1, q2, valid = f["q1"][::k, ::k], f["q2"][::k, ::k], f["valid"][::k, ::k]
    H, W = q1.shape
    rgb = np.array(Image.open(os.path.join(CRAG_IMG, folder, "Images", iid + ".png")).convert("RGB").resize((W, H), Image.BOX))
    P = {k_: [] for k_ in ("rgb", "q1", "q2", "valid")}
    for y in range(0, H - PATCH + 1, stride):
        for x in range(0, W - PATCH + 1, stride):
            v = valid[y:y + PATCH, x:x + PATCH]
            if v.mean() < MIN_VALID_FRACTION_FOR_PATCH:
                continue
            P["rgb"].append(rgb[y:y + PATCH, x:x + PATCH]); P["q1"].append(q1[y:y + PATCH, x:x + PATCH])
            P["q2"].append(q2[y:y + PATCH, x:x + PATCH]); P["valid"].append(v)
    if not P["rgb"]:
        return None
    return {k_: np.stack(v_) for k_, v_ in P.items()}


@torch.no_grad()
def patch_means(model, P, device):
    x = torch.from_numpy(P["rgb"].astype(np.float32) / 255.0).permute(0, 3, 1, 2).to(device)
    _, q = model(x)
    q = q.cpu()
    q1t, q2t, vt = (torch.from_numpy(P[k].astype(np.float32 if k != "valid" else bool)) for k in ("q1", "q2", "valid"))
    q1d, q2d, vd = downsample_target_for_loss(q1t, q2t, vt, factor=q1t.shape[-1] // q.shape[-1])
    out = []
    for i in range(q.shape[0]):
        v = vd[i]
        if v.any():
            out.append((q[i, 0][v].mean().item(), q[i, 1][v].mean().item(), q1d[i][v].mean().item(), q2d[i][v].mean().item()))
    return out


def to_S_phi(a, b):
    return np.hypot(a, b), np.mod(0.5 * np.arctan2(b, a), np.pi)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ids = {s: sorted(f[:-4] for f in os.listdir(FIELDS) if f.startswith(s + "_")) for s in ("train", "test")}
    results = {}
    for seed in (42, 11, 22):
        ck = os.path.join(ROOT, "results_v2", "stage29_context", "C3", f"seed_{seed}", "checkpoints", "checkpoint_final.pt")
        m = Model3LRF().to(device).eval()
        m.load_state_dict(torch.load(ck, map_location=device))
        img_pred, img_t, all_patches = [], [], []
        n_img, n_patch = 0, 0
        for s in ("train", "test"):
            for iid in ids[s]:
                P = image_patches(s, iid)
                if P is None:
                    continue
                pm = []
                for j in range(0, len(P["rgb"]), 64):
                    pm += patch_means(m, {k: v[j:j + 64] for k, v in P.items()}, device)
                if not pm:
                    continue
                pm = np.array(pm)
                all_patches.append(pm)
                img_pred.append(pm[:, :2].mean(0)); img_t.append(pm[:, 2:].mean(0))
                n_img += 1; n_patch += len(pm)
        ip, it = np.array(img_pred), np.array(img_t)
        Sp, php = to_S_phi(ip[:, 0], ip[:, 1]); St, pht = to_S_phi(it[:, 0], it[:, 1])
        img_m = compute_full_metrics(Sp, php, St, pht, seed=3)
        ap = np.concatenate(all_patches)
        if len(ap) > 5000:  # Stage 17's patch-level rule: deterministic 5000-patch subsample, seed 42
            ap = ap[np.random.default_rng(42).choice(len(ap), size=5000, replace=False)]
        Sp2, php2 = to_S_phi(ap[:, 0], ap[:, 1]); St2, pht2 = to_S_phi(ap[:, 2], ap[:, 3])
        patch_m = compute_full_metrics(Sp2, php2, St2, pht2, seed=3)
        results[seed] = {"n_images": n_img, "n_patches_valid": n_patch, "image_level_pooled": img_m, "patch_level_pooled": patch_m}
        print(f"seed {seed}: {n_img} images, {n_patch} patches | image-level A={img_m['A_angular_correspondence']['glass_delta']:.4f} "
              f"r={img_m['B_order_magnitude_correlation']['pearson_r']:.4f} C={img_m['C_tensor_similarity']['glass_delta']:.4f} | "
              f"patch-level A={patch_m['A_angular_correspondence']['glass_delta']:.4f} r={patch_m['B_order_magnitude_correlation']['pearson_r']:.4f} "
              f"C={patch_m['C_tensor_similarity']['glass_delta']:.4f}", flush=True)
    with open(os.path.join(OUT, "crag_C3_results.json"), "w") as f:
        json.dump(results, f, indent=2, default=float)
