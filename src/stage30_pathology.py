"""
STAGE 30 E7 (exploratory; docs_v2/stage30_strengthening_protocol.md): does the orientation learned by the
context-matched model differ between benign and malignant glands? Full-image inference of the C3
checkpoints on the 80 held-out GlaS images (prediction bilinearly resized to native resolution, as in the
qualitative figure). Image-level features over the reference-valid pixels:
  mean_S    = mean of the predicted order magnitude |q|
  coherence = |mean q| / mean |q|   (global nematic alignment of the predicted field)
averaged over the available C3 seeds; the same features from the reference field. Benign vs malignant:
Mann-Whitney U (two-sided), Holm correction over the two predicted features, AUROC = U / (n0 n1).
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

ROOT = os.path.join(os.path.dirname(__file__), "..")
S29 = os.path.join(ROOT, "results_v2", "stage29_context")
FIELDS = os.path.join(ROOT, "results_v2", "anatomy_targets", "stage4_fields")
OUT = os.path.join(ROOT, "results_v2", "stage30", "E7_pathology")


def feats(q1, q2, v):
    a, b = q1[v], q2[v]
    s = np.hypot(a, b)
    return {"mean_S": float(s.mean()), "coherence": float(np.hypot(a.mean(), b.mean()) / (s.mean() + 1e-8))}


def holm(ps):
    order = np.argsort(ps); m = len(ps); adj = np.empty(m); run = 0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (m - r) * ps[i])); adj[i] = run
    return adj.tolist()


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    man = pd.read_csv(os.path.join(ROOT, "data_manifests", "glas_manifest_stage3_finalized.csv"))
    held = man[man.canonical_split.isin(["testA", "testB"])].sort_values("image_id")
    seeds = [s for s in (42, 11, 22, 33, 55) if os.path.isfile(os.path.join(S29, "C3", f"seed_{s}", "checkpoints", "checkpoint_final.pt"))]
    models = []
    for s in seeds:
        m = Model3LRF().to(device).eval()
        m.load_state_dict(torch.load(os.path.join(S29, "C3", f"seed_{s}", "checkpoints", "checkpoint_final.pt"), map_location=device))
        models.append(m)
    rows = []
    for _, r in held.iterrows():
        ref = np.load(os.path.join(FIELDS, f"{r.image_id}.npz"))
        v = ref["valid"]
        if v.sum() == 0:
            continue
        rgb = np.array(Image.open(os.path.join(ROOT, r.image_path)).convert("RGB"))
        per = [feats(*predict_full(m, rgb, 0.5, device), v) for m in models]
        row = {"image_id": r.image_id, "label": int(r.grade_label)}
        for k in ("mean_S", "coherence"):
            row[f"pred_{k}"] = float(np.mean([p[k] for p in per]))
        rf = feats(ref["q1"], ref["q2"], v)
        row.update({f"ref_{k}": rf[k] for k in rf})
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "image_features.csv"), index=False)
    res = {"seeds": seeds, "n_images": len(df), "n_benign": int((df.label == 0).sum()), "n_malignant": int((df.label == 1).sum())}
    for src in ("pred", "ref"):
        ps, out = [], {}
        for k in ("mean_S", "coherence"):
            b, m = df.loc[df.label == 0, f"{src}_{k}"], df.loc[df.label == 1, f"{src}_{k}"]
            u, p = mannwhitneyu(m, b, alternative="two-sided")
            out[k] = {"median_benign": float(b.median()), "median_malignant": float(m.median()), "p": float(p),
                      "auroc_malignant_higher": float(u / (len(b) * len(m)))}
            ps.append(p)
        for k, pa in zip(("mean_S", "coherence"), holm(ps)):
            out[k]["p_holm"] = pa
        res[src] = out
    res["pred_vs_ref_spearman"] = {k: float(df[f"pred_{k}"].corr(df[f"ref_{k}"], method="spearman")) for k in ("mean_S", "coherence")}
    json.dump(res, open(os.path.join(OUT, "pathology_results.json"), "w"), indent=2)
    print(json.dumps(res, indent=2))
