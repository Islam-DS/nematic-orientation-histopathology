"""
STAGE 31 B1 (docs_v2/stage31_reviewer_protocol.md): classical structure-tensor orientation baseline.
Parameters (integration scale, sign, gain) are chosen on the development patches only, then evaluated once
on the held-out half-scale patches with the unchanged stage27 evaluate_criteria_ABC. A full-image variant
(tensor computed on the whole half-scale image, same parameters) is reported alongside.
"""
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
from stage30_seg_baseline import FixedPredictions, PATCH, STRIDE, K, FIELDS
from phase2_calibration import MIN_VALID_FRACTION_FOR_PATCH

ROOT = os.path.join(os.path.dirname(__file__), "..")
CACHE = os.path.join(ROOT, "results_v2", "stage29_context", "cache_scale0.5")
OUT = os.path.join(ROOT, "results_v2", "stage31", "B1_structure_tensor")
SIGMAS = (2, 4, 8, 16, 32)


def st_field(rgb, sigma_i, sigma_d=1.0):
    g = rgb.astype(np.float64).mean(axis=-1) / 255.0
    gx = ndimage.gaussian_filter(g, sigma_d, order=(0, 1), mode="reflect")
    gy = ndimage.gaussian_filter(g, sigma_d, order=(1, 0), mode="reflect")
    jxx = ndimage.gaussian_filter(gx * gx, sigma_i, mode="reflect")
    jyy = ndimage.gaussian_filter(gy * gy, sigma_i, mode="reflect")
    jxy = ndimage.gaussian_filter(gx * gy, sigma_i, mode="reflect")
    tr = jxx + jyy + 1e-12
    # image rows increase downwards; the reference uses the same pixel-coordinate convention (y = row)
    return np.stack([(jxx - jyy) / tr, 2 * jxy / tr]).astype(np.float32)


def to_grid(fields):
    return F.avg_pool2d(torch.from_numpy(np.stack(fields)), 2)


def evaluate(q, arrs):
    return s27.evaluate_criteria_ABC(FixedPredictions(q), arrs, "cpu")


def summary(res):
    m = res["pooled"]["metrics"]
    return {"A": m["A_angular_correspondence"]["glass_delta"], "B": m["B_order_magnitude_correlation"]["pearson_r"],
            "C": m["C_tensor_similarity"]["glass_delta"]}


def per_patch_S(q, arrs):
    q1, q2 = q[:, 0].numpy(), q[:, 1].numpy()
    t1, t2 = F.avg_pool2d(torch.from_numpy(arrs["q1"])[:, None], 2)[:, 0].numpy(), F.avg_pool2d(torch.from_numpy(arrs["q2"])[:, None], 2)[:, 0].numpy()
    v = F.max_pool2d(torch.from_numpy(arrs["valid"]).float()[:, None], 2)[:, 0].numpy() > 0
    sp, st = [], []
    for i in range(len(q1)):
        if v[i].any():
            sp.append(np.hypot(q1[i][v[i]].mean(), q2[i][v[i]].mean())); st.append(np.hypot(t1[i][v[i]].mean(), t2[i][v[i]].mean()))
    return np.array(sp), np.array(st)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    dev = s27.load_cache(os.path.join(CACHE, "dev.npz"))
    A = s27.load_cache(os.path.join(CACHE, "testA.npz")); B = s27.load_cache(os.path.join(CACHE, "testB.npz"))
    # ---- selection on development patches only
    sel = []
    for sig in SIGMAS:
        base = to_grid([st_field(x, sig) for x in dev["rgb"]])
        for sign in (1, -1):
            q = sign * base
            sp, st = per_patch_S(q, dev)
            gain = float((sp * st).sum() / (sp * sp).sum())
            r = summary(evaluate(q * gain, {"dev": dev}))
            r.update({"sigma_i": sig, "sign": sign, "gain": gain}); sel.append(r)
            print("dev", r)
    sel_df = pd.DataFrame(sel); sel_df.to_csv(os.path.join(OUT, "dev_selection.csv"), index=False)
    best = sel_df.sort_values("C", ascending=False).iloc[0]
    sig, sign, gain = int(best.sigma_i), int(best.sign), float(best.gain)
    print("selected", dict(best))
    # ---- held-out, patch-based
    qs = []
    for arrs in (A, B):
        qs.append(sign * gain * to_grid([st_field(x, sig) for x in arrs["rgb"]]))
    res_patch = s27.evaluate_criteria_ABC(FixedPredictions(torch.cat(qs)), {"testA": A, "testB": B}, "cpu")
    # ---- held-out, full-image variant (same parameters, same patch positions)
    rows = pd.read_csv(os.path.join(ROOT, "data_manifests", "glas_manifest_stage3_finalized.csv"))
    qf = []
    for split, cache in (("testA", A), ("testB", B)):
        ids = []
        for _, row in rows[rows.canonical_split == split].sort_values("image_id").iterrows():
            f = np.load(os.path.join(FIELDS, f"{row.image_id}.npz"))
            rv = f["valid"][::K, ::K]; H, W = rv.shape
            rgb = np.array(Image.open(os.path.join(ROOT, row.image_path)).convert("RGB").resize((W, H), Image.BOX))
            fld = st_field(rgb, sig)
            for y in range(0, H - PATCH + 1, STRIDE):
                for x in range(0, W - PATCH + 1, STRIDE):
                    if rv[y:y + PATCH, x:x + PATCH].mean() < MIN_VALID_FRACTION_FOR_PATCH:
                        continue
                    qf.append(fld[:, y:y + PATCH, x:x + PATCH]); ids.append(row.image_id)
        assert list(ids) == list(cache["image_id"]), "patch positions differ from the cache"
    res_full = s27.evaluate_criteria_ABC(FixedPredictions(sign * gain * to_grid(qf)), {"testA": A, "testB": B}, "cpu")
    out = {"selected": {"sigma_i": sig, "sign": sign, "gain": gain}, "patch": res_patch, "full_image": res_full}
    json.dump(out, open(os.path.join(OUT, "evaluation_results.json"), "w"), indent=2)
    print(json.dumps({"selected": out["selected"], "patch": summary(res_patch), "full_image": summary(res_full)}, indent=2))
