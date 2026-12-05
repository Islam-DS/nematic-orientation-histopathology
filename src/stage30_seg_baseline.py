"""
STAGE 30 E6 (docs_v2/stage30_strengthening_protocol.md): segmentation-based baseline ("segment, then measure").
A plain U-Net is trained to predict a binary gland mask on the half-scale canonical train_inner images (dev
early stopping), then on each held-out image: threshold 0.5 -> nearest upsampling to native resolution ->
connected components -> the UNCHANGED reference code (anatomy_targets.analyze_glands + build_full_image_field)
-> field subsampled [::2, ::2] as in the half-scale cache. Patches are taken at exactly the cache positions and
scored with the UNCHANGED stage27 evaluate_criteria_ABC (per-patch means over reference-valid cells).
Usage: python stage30_seg_baseline.py --seed 42
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from scipy import ndimage

sys.path.insert(0, os.path.dirname(__file__))
import stage27_train_and_evaluate as s27
from anatomy_targets import analyze_glands, build_full_image_field
from phase2_calibration import MIN_VALID_FRACTION_FOR_PATCH
from stage27_build_patch_cache import stratified_inner_dev_split
from stage30_models import UNetSeg

ROOT = os.path.join(os.path.dirname(__file__), "..")
FIELDS = os.path.join(ROOT, "results_v2", "anatomy_targets", "stage4_fields")
CACHE = os.path.join(ROOT, "results_v2", "stage29_context", "cache_scale0.5")
OUT = os.path.join(ROOT, "results_v2", "stage30", "E6_segmentation")
PATCH, STRIDE, K = 128, 48, 2


def load_image(row):
    f = np.load(os.path.join(FIELDS, f"{row.image_id}.npz"))
    H, W = f["valid"][::K, ::K].shape
    rgb = np.array(Image.open(os.path.join(ROOT, row.image_path)).convert("RGB").resize((W, H), Image.BOX))
    inst = np.array(Image.open(os.path.join(ROOT, row.mask_path)))
    return rgb, (inst[::K, ::K] > 0), inst.shape


def predict_full(model, rgb, device):
    x = torch.from_numpy(rgb.astype(np.float32) / 255.0).permute(2, 0, 1)[None].to(device)
    H, W = rgb.shape[:2]
    ph, pw = (-H) % 8, (-W) % 8
    x = F.pad(x, (0, pw, 0, ph), mode="reflect")
    with torch.no_grad():
        p = torch.sigmoid(model(x))[0, :H, :W].cpu().numpy()
    return p


def train(seed, rows, device, out_dir):
    train_ids = sorted(rows.loc[rows.canonical_split == "train", "image_id"])
    inner, dev = stratified_inner_dev_split(train_ids, rows, test_size=0.2, seed=42)
    tr = [load_image(r) for _, r in rows[rows.image_id.isin(set(inner))].sort_values("image_id").iterrows()]
    dv = [load_image(r) for _, r in rows[rows.image_id.isin(set(dev))].sort_values("image_id").iterrows()]
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = UNetSeg().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=s27.LR)
    best, best_state, bad, hist = float("inf"), None, 0, []
    t0 = time.time()
    steps = 32  # batches per epoch (32 x 32 = 1024 random crops, about the number of train_inner patches)
    for ep in range(s27.MAX_EPOCHS):
        model.train()
        for _ in range(steps):
            xs, ys = [], []
            for _ in range(s27.BATCH_SIZE):
                rgb, m, _ = tr[rng.integers(len(tr))]
                y0, x0 = rng.integers(0, rgb.shape[0] - PATCH + 1), rng.integers(0, rgb.shape[1] - PATCH + 1)
                xs.append(rgb[y0:y0 + PATCH, x0:x0 + PATCH]); ys.append(m[y0:y0 + PATCH, x0:x0 + PATCH])
            x = torch.from_numpy(np.stack(xs).astype(np.float32) / 255.0).permute(0, 3, 1, 2).to(device)
            y = torch.from_numpy(np.stack(ys).astype(np.float32)).to(device)
            opt.zero_grad()
            loss = F.binary_cross_entropy_with_logits(model(x), y)
            loss.backward(); opt.step()
        model.eval()
        dl = []
        for rgb, m, _ in dv:
            p = np.clip(predict_full(model, rgb, device), 1e-6, 1 - 1e-6)
            dl.append(float(-(m * np.log(p) + (1 - m) * np.log(1 - p)).mean()))
        dl = float(np.mean(dl)); hist.append({"epoch": ep, "dev_bce": dl})
        print(f"  [seg seed {seed}] epoch {ep} dev_bce {dl:.4f}")
        if dl < best - 1e-5:
            best, best_state, bad = dl, {k: v.clone() for k, v in model.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= s27.PATIENCE:
                break
    model.load_state_dict(best_state); model.eval()
    os.makedirs(out_dir, exist_ok=True)
    torch.save(model.state_dict(), os.path.join(out_dir, "checkpoint_final.pt"))
    json.dump({"seed": seed, "history": hist, "best_dev_bce": best, "minutes": (time.time() - t0) / 60,
               "n_params": sum(p.numel() for p in model.parameters())}, open(os.path.join(out_dir, "training.json"), "w"), indent=2)
    return model


class FixedPredictions:
    """Stands in for a network in stage27 evaluate_criteria_ABC: returns precomputed (N, 2, 64, 64) fields in order."""
    def __init__(self, q):
        self.q, self.i = q, 0

    def __call__(self, x):
        n = x.shape[0]
        out = self.q[self.i:self.i + n]; self.i += n
        return torch.zeros(n, 2), out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    a = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rows = pd.read_csv(os.path.join(ROOT, "data_manifests", "glas_manifest_stage3_finalized.csv"))
    out_dir = os.path.join(OUT, f"seed_{a.seed}")
    model = train(a.seed, rows, device, out_dir)

    splits, seg_stats = {}, []
    for split in ("testA", "testB"):
        cache = s27.load_cache(os.path.join(CACHE, f"{split}.npz"))
        preds, refq1, ids = [], [], []
        for _, row in rows[rows.canonical_split == split].sort_values("image_id").iterrows():
            rgb, gt, native_shape = load_image(row)
            p = predict_full(model, rgb, device) > 0.5
            up = np.repeat(np.repeat(p, K, 0), K, 1)
            full = np.zeros(native_shape, bool)
            h, w = min(up.shape[0], native_shape[0]), min(up.shape[1], native_shape[1])
            full[:h, :w] = up[:h, :w]
            lab, n = ndimage.label(full)
            fld = build_full_image_field(lab, analyze_glands(lab))
            pq1, pq2 = fld["q1"][::K, ::K], fld["q2"][::K, ::K]
            ref = np.load(os.path.join(FIELDS, f"{row.image_id}.npz"))
            rq1, rv = ref["q1"][::K, ::K], ref["valid"][::K, ::K]
            dice = 2 * (p & gt).sum() / max(p.sum() + gt.sum(), 1)
            seg_stats.append({"image_id": row.image_id, "n_components": int(n), "dice_half_scale": float(dice)})
            H, W = rv.shape
            for y in range(0, H - PATCH + 1, STRIDE):
                for x in range(0, W - PATCH + 1, STRIDE):
                    if rv[y:y + PATCH, x:x + PATCH].mean() < MIN_VALID_FRACTION_FOR_PATCH:
                        continue
                    preds.append(np.stack([pq1[y:y + PATCH, x:x + PATCH], pq2[y:y + PATCH, x:x + PATCH]]))
                    refq1.append(rq1[y:y + PATCH, x:x + PATCH]); ids.append(row.image_id)
        assert len(preds) == len(cache["label"]) and list(ids) == list(cache["image_id"]), "patch positions differ from the cache"
        assert np.allclose(np.stack(refq1), cache["q1"]), "reference patches differ from the cache"
        q = torch.from_numpy(np.stack(preds).astype(np.float32))
        q = F.avg_pool2d(q, 2)  # same 2x2 averaging as the reference (downsample_target_for_loss)
        splits[split] = (cache, q)

    qall = torch.cat([splits["testA"][1], splits["testB"][1]])
    res = s27.evaluate_criteria_ABC(FixedPredictions(qall), {"testA": splits["testA"][0], "testB": splits["testB"][0]}, "cpu")
    out = {"seed": a.seed, "criteria_A_B_C": res, "segmentation": seg_stats,
           "mean_dice_half_scale": float(np.mean([s["dice_half_scale"] for s in seg_stats]))}
    json.dump(out, open(os.path.join(out_dir, "evaluation_results.json"), "w"), indent=2)
    m = res["pooled"]["metrics"]
    print(json.dumps({"A": m["A_angular_correspondence"]["glass_delta"], "B": m["B_order_magnitude_correlation"]["pearson_r"],
                      "C": m["C_tensor_similarity"]["glass_delta"], "dice": out["mean_dice_half_scale"]}, indent=2))
