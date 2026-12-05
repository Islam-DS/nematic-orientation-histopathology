"""
STAGE 32 analyses without training (docs_v2/stage32_reviewer2_protocol.md): A1-A5.
Writes results_v2/stage32/analyses.json.
"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(__file__))
import stage27_train_and_evaluate as s27
from stage11_geometric_validation import compute_full_metrics, get_predictions
from stage29_context_models import Model3LRF
from model3_typed_equivariant import Model3TypedEquivariant

ROOT = os.path.join(os.path.dirname(__file__), "..")
R = os.path.join(ROOT, "results_v2")
OUT = os.path.join(R, "stage32")
HALF = os.path.join(R, "stage29_context", "cache_scale0.5")
NATIVE = os.path.join(R, "baselines", "_patch_cache")
M3_DIR = os.path.join(R, "stage27_robustness", "multi_seed")
C3_DIR = os.path.join(R, "stage29_context", "C3")
SEEDS = (42, 11, 22, 33, 55)


def heldout(cache):
    A = s27.load_cache(os.path.join(cache, "testA.npz")); B = s27.load_cache(os.path.join(cache, "testB.npz"))
    return {k: np.concatenate([A[k], B[k]]) for k in A}


def raw_preds(factory, ckdir, cache, device):
    cat = heldout(cache); out = []
    for s in SEEDS:
        m = factory().to(device).eval()
        m.load_state_dict(torch.load(os.path.join(ckdir, f"seed_{s}", "checkpoints", "checkpoint_final.pt"), map_location=device))
        with torch.no_grad():
            out.append(get_predictions(m, cat, device))
        del m
    return out


def metrics_abc(q1p, q2p, q1t, q2t, v):
    Sp, pp, St, pt, hv = s27.per_patch_scalar_qs(q1p, q2p, q1t, q2t, v)
    m = compute_full_metrics(Sp[hv], pp[hv], St[hv], pt[hv])
    return {"n": int(hv.sum()), "A": m["A_angular_correspondence"]["glass_delta"],
            "B": m["B_order_magnitude_correlation"]["pearson_r"], "C": m["C_tensor_similarity"]["glass_delta"]}, Sp, pp, St, pt, hv


def a1_low_magnitude(preds):
    res = {}
    for tau in (0.0, 0.05, 0.10):
        per = []
        for q1p, q2p, q1t, q2t, v in preds:
            _, Sp, pp, St, pt, hv = metrics_abc(q1p, q2p, q1t, q2t, v)
            keep = hv & (Sp >= tau)
            if keep.sum() < 20:
                per.append({"retained": float(keep.sum() / hv.sum()), "A": None}); continue
            m = compute_full_metrics(Sp[keep], pp[keep], St[keep], pt[keep])
            per.append({"retained": float(keep.sum() / hv.sum()), "A": m["A_angular_correspondence"]["glass_delta"]})
        As = [p["A"] for p in per if p["A"] is not None]
        res[str(tau)] = {"retained_mean": float(np.mean([p["retained"] for p in per])), "A_mean": float(np.mean(As)) if As else None,
                         "A_sd": float(np.std(As, ddof=1)) if len(As) > 1 else None, "n_seeds_evaluable": len(As), "per_seed": per}
    return res


def a3_threshold(preds):
    res = {}
    for tau in (0.15, 0.25, 0.35):
        per = []
        for q1p, q2p, q1t, q2t, v in preds:
            vv = v & (torch.hypot(q1t, q2t) >= tau)
            per.append(metrics_abc(q1p, q2p, q1t, q2t, vv)[0])
        res[str(tau)] = {k: float(np.mean([p[k] for p in per])) for k in ("n", "A", "B", "C")}
        res[str(tau)].update({k + "_sd": float(np.std([p[k] for p in per], ddof=1)) for k in ("A", "B", "C")})
        res[str(tau)]["n_seeds_meeting_ABC"] = int(sum(p["A"] >= 0.5 and p["B"] >= 0.3 and p["C"] >= 0.5 for p in per))
    return res


def a2_gland_sizes(glands):
    v = glands[glands.validity_category == "valid"]
    ext = 4 * np.sqrt(v.lambda1.clip(lower=0).values)
    rfs = {"compact native (21)": 21, "compact half (42)": 42, "compact quarter (84)": 84, "proposed half (218)": 218,
           "patch native (128)": 128, "patch half (256)": 256}
    return {"n_valid": int(len(ext)), "percentiles_native_px": {str(p): float(np.percentile(ext, p)) for p in (25, 50, 75, 90)},
            "fraction_longer_than": {k: float((ext > r).mean()) for k, r in rfs.items()}}


def a3_exclusions(glands, manifest):
    g = glands.merge(manifest[["image_id", "grade_label"]], on="image_id")
    tab = g.groupby(["grade_label", "validity_category"]).size().unstack(fill_value=0)
    out = {}
    for lab, row in tab.iterrows():
        n = int(row.sum())
        out["benign" if lab == 0 else "malignant"] = {"n_glands": n, **{k: int(c) for k, c in row.items()},
                                                      "fraction_valid": float(row.get("valid", 0) / n)}
    return out


def a4_pd_split():
    m = pd.read_csv(os.path.join(R, "stage27_robustness", "patient_sensitivity", "glas_manifest_patient_disjoint.csv"))
    out = {}
    for grp, d in m.groupby("patient_disjoint_group"):
        out[grp] = {"n_patients": int(d.patient_id.nunique()), "n_images": int(len(d)),
                    "n_benign_images": int((d.grade_label == 0).sum()), "n_malignant_images": int((d.grade_label == 1).sum()),
                    "images_per_patient_min_median_max": [int(x) for x in d.groupby("patient_id").size().agg(["min", "median", "max"])]}
    sub = os.path.join(R, "stage30", "cache_pd_scale0.5")
    for split in ("train_inner", "dev", "held_out"):
        c = np.load(os.path.join(sub, f"{split}.npz"), allow_pickle=True)
        out[f"cache_{split}"] = {"n_images": int(len(set(c["image_id"].tolist()))), "n_patches": int(len(c["label"]))}
    return out


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    manifest = pd.read_csv(os.path.join(ROOT, "data_manifests", "glas_manifest_stage3_finalized.csv"))
    glands = pd.read_csv(os.path.join(R, "anatomy_targets", "stage4_gland_manifest.csv"))
    res = {"A2_gland_sizes": a2_gland_sizes(glands), "A3_exclusions_by_grade": a3_exclusions(glands, manifest),
           "A4_patient_disjoint_split": a4_pd_split()}
    boot = os.path.join(R, "stage31", "B3_bootstrap", "bootstrap_results.json")
    res["A5_bootstrap_C3"] = json.load(open(boot))["results"].get("C3") if os.path.isfile(boot) else None
    c3 = raw_preds(lambda: Model3LRF(), C3_DIR, HALF, device)
    res["A1_low_magnitude"] = {"C3": a1_low_magnitude(c3)}
    res["A3_threshold_C3"] = a3_threshold(c3)
    del c3
    m3 = raw_preds(lambda: Model3TypedEquivariant(n_classes=2, c1=8, c2=8), M3_DIR, NATIVE, device)
    res["A1_low_magnitude"]["M3"] = a1_low_magnitude(m3)
    os.makedirs(OUT, exist_ok=True)
    json.dump(res, open(os.path.join(OUT, "analyses.json"), "w"), indent=2)
    print(json.dumps({k: v for k, v in res.items() if k != "A1_low_magnitude"}, indent=2))
    for k, v in res["A1_low_magnitude"].items():
        print(k, {t: (round(x["retained_mean"], 3), x["A_mean"]) for t, x in v.items()})
