"""
STAGE 31 B3 (docs_v2/stage31_reviewer_protocol.md): image-level cluster bootstrap of Criteria A-C.
Step 1 (--extract): per-patch (S, phi) of prediction and reference on the held-out half-scale patches for
every method and seed (unchanged stage27 get_predictions / per_patch_scalar_qs) -> per_patch/<method>_<seed>.npz
Step 2 (--boot): 2000 image-level resamples (seed 0); for each, the criteria (exact reimplementation of
stage11 compute_full_metrics: all-pairs re-pairing null for the two Glass's Deltas, Pearson r) per seed,
averaged over seeds; paired differences proposed minus method. 95% percentile intervals.
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from scipy import ndimage

sys.path.insert(0, os.path.dirname(__file__))
import stage27_train_and_evaluate as s27
from stage11_geometric_validation import get_predictions
from stage29_context_models import Model3LRF, CNNLRF

ROOT = os.path.join(os.path.dirname(__file__), "..")
R = os.path.join(ROOT, "results_v2")
CACHE = os.path.join(R, "stage29_context", "cache_scale0.5")
OUT = os.path.join(R, "stage31", "B3_bootstrap")
PP = os.path.join(OUT, "per_patch")


def nets():
    from stage31_models import ResNetQ
    return {"C3": (lambda: Model3LRF(), os.path.join(R, "stage29_context", "C3")),
            "C4": (lambda: CNNLRF(width=32), os.path.join(R, "stage29_context", "C4")),
            "A1": (lambda: CNNLRF(width=32), os.path.join(R, "stage30", "A1")),
            "A2": (lambda: CNNLRF(width=21), os.path.join(R, "stage30", "A2")),
            "B2": (lambda: ResNetQ(pretrained=False), os.path.join(R, "stage31", "B2"))}


def save(name, S_pred, phi_pred, S_t, phi_t, has_valid, image_id):
    np.savez(os.path.join(PP, f"{name}.npz"), S_pred=S_pred[has_valid], phi_pred=phi_pred[has_valid], S_t=S_t[has_valid],
             phi_t=phi_t[has_valid], image_id=image_id[has_valid])


def from_q(q, arrs_list, name):
    """q: (N, 2, h, w) predictions for the concatenated arrays, in order."""
    from stage30_seg_baseline import FixedPredictions
    fp = FixedPredictions(q)
    cat = {k: np.concatenate([a[k] for a in arrs_list]) for k in arrs_list[0]}
    q1p, q2p, q1t, q2t, v = get_predictions(fp, cat, "cpu")
    save(name, *s27.per_patch_scalar_qs(q1p, q2p, q1t, q2t, v), cat["image_id"])


def extract(device):
    os.makedirs(PP, exist_ok=True)
    A = s27.load_cache(os.path.join(CACHE, "testA.npz")); B = s27.load_cache(os.path.join(CACHE, "testB.npz"))
    cat = {k: np.concatenate([A[k], B[k]]) for k in A}
    with torch.no_grad():
        for meth, (fac, d) in nets().items():
            for ck in sorted(glob.glob(os.path.join(d, "seed_*", "checkpoints", "checkpoint_final.pt"))):
                seed = ck.split("seed_")[1].split(os.sep)[0]
                m = fac().to(device).eval(); m.load_state_dict(torch.load(ck, map_location=device))
                q1p, q2p, q1t, q2t, v = get_predictions(m, cat, device)
                save(f"{meth}_{seed}", *s27.per_patch_scalar_qs(q1p, q2p, q1t, q2t, v), cat["image_id"])
                print("extracted", meth, seed)
    # segmentation pipeline: re-run inference of the saved checkpoints exactly as stage30_seg_baseline
    import stage30_seg_baseline as sb
    from anatomy_targets import analyze_glands, build_full_image_field
    from phase2_calibration import MIN_VALID_FRACTION_FOR_PATCH
    from stage30_models import UNetSeg
    rows = pd.read_csv(os.path.join(ROOT, "data_manifests", "glas_manifest_stage3_finalized.csv"))
    for ck in sorted(glob.glob(os.path.join(R, "stage30", "E6_segmentation", "seed_*", "checkpoint_final.pt"))):
        seed = ck.split("seed_")[1].split(os.sep)[0]
        m = UNetSeg().to(device).eval(); m.load_state_dict(torch.load(ck, map_location=device))
        preds = []
        for split in ("testA", "testB"):
            for _, row in rows[rows.canonical_split == split].sort_values("image_id").iterrows():
                rgb, gt, native_shape = sb.load_image(row)
                p = sb.predict_full(m, rgb, device) > 0.5
                up = np.repeat(np.repeat(p, sb.K, 0), sb.K, 1)
                full = np.zeros(native_shape, bool); h, w = min(up.shape[0], native_shape[0]), min(up.shape[1], native_shape[1])
                full[:h, :w] = up[:h, :w]
                lab, _ = ndimage.label(full)
                fld = build_full_image_field(lab, analyze_glands(lab))
                pq1, pq2 = fld["q1"][::sb.K, ::sb.K], fld["q2"][::sb.K, ::sb.K]
                rv = np.load(os.path.join(sb.FIELDS, f"{row.image_id}.npz"))["valid"][::sb.K, ::sb.K]
                H, W = rv.shape
                for y in range(0, H - sb.PATCH + 1, sb.STRIDE):
                    for x in range(0, W - sb.PATCH + 1, sb.STRIDE):
                        if rv[y:y + sb.PATCH, x:x + sb.PATCH].mean() < MIN_VALID_FRACTION_FOR_PATCH:
                            continue
                        preds.append(np.stack([pq1[y:y + sb.PATCH, x:x + sb.PATCH], pq2[y:y + sb.PATCH, x:x + sb.PATCH]]))
        q = F.avg_pool2d(torch.from_numpy(np.stack(preds).astype(np.float32)), 2)
        from_q(q, [A, B], f"SEG_{seed}"); print("extracted SEG", seed)
    # structure tensor (selected parameters)
    import stage31_structure_tensor as st
    sel = json.load(open(os.path.join(R, "stage31", "B1_structure_tensor", "evaluation_results.json")))["selected"]
    q = torch.cat([sel["sign"] * sel["gain"] * st.to_grid([st.st_field(x, sel["sigma_i"]) for x in a["rgb"]]) for a in (A, B)])
    from_q(q, [A, B], "B1_0"); print("extracted B1")


def ang(a, b):
    d = np.abs(a - b) % np.pi
    return np.minimum(d, np.pi - d)


def criteria(Sp, pp, St, pt):
    n = len(Sp); mask = ~np.eye(n, dtype=bool)
    e = np.degrees(ang(pp, pt)); nul = np.degrees(ang(pp[:, None], pt[None, :]))[mask]
    Ad = (nul.mean() - e.mean()) / (nul.std() + 1e-8)
    Br = np.corrcoef(Sp, St)[0, 1]
    q1p, q2p, q1t, q2t = Sp * np.cos(2 * pp), Sp * np.sin(2 * pp), St * np.cos(2 * pt), St * np.sin(2 * pt)
    D = np.hypot(q1p - q1t, q2p - q2t); Dn = np.hypot(q1p[:, None] - q1t[None, :], q2p[:, None] - q2t[None, :])[mask]
    Cd = (Dn.mean() - D.mean()) / (Dn.std() + 1e-8)
    return np.array([Ad, Br, Cd])


def boot(n_boot=2000):
    files = sorted(glob.glob(os.path.join(PP, "*.npz")))
    data = {}
    for f in files:
        meth, seed = os.path.basename(f)[:-4].rsplit("_", 1)
        data.setdefault(meth, {})[seed] = dict(np.load(f))
    images = np.unique(data["C3"][next(iter(data["C3"]))]["image_id"])
    # check same patch set and order for all
    ref_ids = data["C3"][next(iter(data["C3"]))]["image_id"]
    for meth in data:
        for s in data[meth]:
            assert (data[meth][s]["image_id"] == ref_ids).all(), (meth, s)
    groups = {im: np.nonzero(ref_ids == im)[0] for im in images}

    def seedmean(meth, idx):
        return np.mean([criteria(d["S_pred"][idx], d["phi_pred"][idx], d["S_t"][idx], d["phi_t"][idx]) for d in data[meth].values()], axis=0)

    full = np.arange(len(ref_ids))
    point = {m: seedmean(m, full) for m in data}
    rng = np.random.default_rng(0)
    bs = {m: [] for m in data}
    for b in range(n_boot):
        pick = rng.choice(images, len(images), replace=True)
        idx = np.concatenate([groups[im] for im in pick])
        for m in data:
            bs[m].append(seedmean(m, idx))
        if b % 200 == 0:
            print("boot", b)
    out = {}
    for m in data:
        arr = np.array(bs[m]); out[m] = {"n_seeds": len(data[m]), "point": point[m].tolist(),
                                         "ci95_lo": np.percentile(arr, 2.5, axis=0).tolist(), "ci95_hi": np.percentile(arr, 97.5, axis=0).tolist()}
        if m != "C3":
            d = np.array(bs["C3"]) - arr
            out[m]["diff_C3_minus"] = {"point": (point["C3"] - point[m]).tolist(), "ci95_lo": np.percentile(d, 2.5, axis=0).tolist(),
                                       "ci95_hi": np.percentile(d, 97.5, axis=0).tolist()}
    json.dump({"order": ["A_glass_delta", "B_pearson_r", "C_glass_delta"], "n_images": len(images), "n_boot": n_boot, "results": out},
              open(os.path.join(OUT, "bootstrap_results.json"), "w"), indent=2)
    for m, v in out.items():
        print(m, np.round(v["point"], 3), np.round(v["ci95_lo"], 3), np.round(v["ci95_hi"], 3),
              "" if m == "C3" else ("diff", np.round(v["diff_C3_minus"]["ci95_lo"], 3), np.round(v["diff_C3_minus"]["ci95_hi"], 3)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--extract", action="store_true"); ap.add_argument("--boot", action="store_true")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    if a.extract:
        extract(a.device)
    if a.boot:
        boot()
