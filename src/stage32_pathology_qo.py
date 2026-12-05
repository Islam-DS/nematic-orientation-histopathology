"""
STAGE 32 E3 (docs_v2/stage32_reviewer2_protocol.md): the Stage 30 E7 pathology analysis repeated unchanged
with the Q-only checkpoints (QO), plus a 2000-resample image bootstrap 95% CI of the coherence AUROC for the
multitask (C3, existing image_features.csv) and the Q-only model.
"""
import json
import os
import sys

import numpy as np
import pandas as pd
import torch
from PIL import Image
from scipy.stats import mannwhitneyu

sys.path.insert(0, os.path.dirname(__file__))
from stage29_context_models import Model3LRF
from stage29_qualitative_figure import predict_full
from stage30_pathology import feats, holm

ROOT = os.path.join(os.path.dirname(__file__), "..")
FIELDS = os.path.join(ROOT, "results_v2", "anatomy_targets", "stage4_fields")
QO = os.path.join(ROOT, "results_v2", "stage32", "QO")
OUT = os.path.join(ROOT, "results_v2", "stage32", "E3_pathology_qonly")
E7 = os.path.join(ROOT, "results_v2", "stage30", "E7_pathology", "image_features.csv")


def auroc_ci(df, col, n_boot=2000, seed=0):
    rng = np.random.default_rng(seed); y = df.label.values; x = df[col].values; out = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y)); yy, xx = y[i], x[i]
        b, m = xx[yy == 0], xx[yy == 1]
        if len(b) and len(m):
            out.append(mannwhitneyu(b, m, alternative="two-sided").statistic / (len(b) * len(m)))  # benign above malignant
    b, m = x[y == 0], x[y == 1]
    point = mannwhitneyu(b, m, alternative="two-sided").statistic / (len(b) * len(m))
    return {"auroc_benign_higher": float(point), "ci95": [float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))]}


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    man = pd.read_csv(os.path.join(ROOT, "data_manifests", "glas_manifest_stage3_finalized.csv"))
    held = man[man.canonical_split.isin(["testA", "testB"])].sort_values("image_id")
    seeds = [s for s in (42, 11, 22, 33, 55) if os.path.isfile(os.path.join(QO, f"seed_{s}", "checkpoints", "checkpoint_final.pt"))]
    models = []
    for s in seeds:
        m = Model3LRF().to(device).eval()
        m.load_state_dict(torch.load(os.path.join(QO, f"seed_{s}", "checkpoints", "checkpoint_final.pt"), map_location=device))
        models.append(m)
    rows = []
    for _, r in held.iterrows():
        ref = np.load(os.path.join(FIELDS, f"{r.image_id}.npz")); v = ref["valid"]
        if v.sum() == 0:
            continue
        rgb = np.array(Image.open(os.path.join(ROOT, r.image_path)).convert("RGB"))
        per = [feats(*predict_full(m, rgb, 0.5, device), v) for m in models]
        row = {"image_id": r.image_id, "label": int(r.grade_label)}
        for k in ("mean_S", "coherence"):
            row[f"pred_{k}"] = float(np.mean([p[k] for p in per]))
        rows.append(row)
    df = pd.DataFrame(rows); df.to_csv(os.path.join(OUT, "image_features.csv"), index=False)
    res = {"seeds": seeds, "n_images": len(df)}
    ps, out = [], {}
    for k in ("mean_S", "coherence"):
        b, m = df.loc[df.label == 0, f"pred_{k}"], df.loc[df.label == 1, f"pred_{k}"]
        u, p = mannwhitneyu(m, b, alternative="two-sided")
        out[k] = {"median_benign": float(b.median()), "median_malignant": float(m.median()), "p": float(p),
                  "auroc_malignant_higher": float(u / (len(b) * len(m)))}
        ps.append(p)
    for k, pa in zip(("mean_S", "coherence"), holm(ps)):
        out[k]["p_holm"] = pa
    res["qonly_pred"] = out
    res["qonly_coherence_auroc"] = auroc_ci(df, "pred_coherence")
    mt = pd.read_csv(E7)
    res["multitask_coherence_auroc"] = auroc_ci(mt, "pred_coherence")
    res["reference_coherence_auroc"] = auroc_ci(mt, "ref_coherence")
    j = df.merge(mt[["image_id", "pred_coherence"]], on="image_id", suffixes=("_qo", "_mt"))
    res["spearman_qonly_vs_multitask_coherence"] = float(j.pred_coherence_qo.corr(j.pred_coherence_mt, method="spearman"))
    json.dump(res, open(os.path.join(OUT, "pathology_results.json"), "w"), indent=2)
    print(json.dumps(res, indent=2))
