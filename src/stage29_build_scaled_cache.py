"""
STAGE 29: build patch caches at a given input scale (docs_v2/stage29_context_experiment_protocol.md).
Images: area-interpolated resize. Stage 4 fields (q1, q2, valid): every k-th pixel (k = 1/scale), which
keeps each gland's constant (q1, q2) value and its validity. Patch size 128, stride 96*scale, the
unchanged 10% valid-pixel retention rule, the canonical image lists (train_inner/dev/testA/testB).
Writes only under results_v2/stage29_context/.
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, os.path.dirname(__file__))
from phase2_calibration import MIN_VALID_FRACTION_FOR_PATCH  # 0.10, unchanged
from stage27_build_patch_cache import stratified_inner_dev_split, save_cache

ROOT = os.path.join(os.path.dirname(__file__), "..")
FIELDS_DIR = os.path.join(ROOT, "results_v2", "anatomy_targets", "stage4_fields")
PATCH = 128


def build(image_ids, manifest, scale):
    k = int(round(1 / scale))
    stride = int(round(96 * scale))
    m = manifest.set_index("image_id")
    out = {key: [] for key in ("rgb", "label", "q1", "q2", "valid", "image_id")}
    for iid in image_ids:
        row = m.loc[iid]
        img = Image.open(os.path.join(ROOT, row["image_path"])).convert("RGB")
        f = np.load(os.path.join(FIELDS_DIR, f"{iid}.npz"))
        q1, q2, valid = f["q1"][::k, ::k], f["q2"][::k, ::k], f["valid"][::k, ::k]
        H, W = q1.shape
        rgb = np.array(img.resize((W, H), Image.BOX))
        for y in range(0, H - PATCH + 1, stride):
            for x in range(0, W - PATCH + 1, stride):
                v = valid[y:y + PATCH, x:x + PATCH]
                if v.mean() < MIN_VALID_FRACTION_FOR_PATCH:
                    continue
                out["rgb"].append(rgb[y:y + PATCH, x:x + PATCH].astype(np.uint8))
                out["q1"].append(q1[y:y + PATCH, x:x + PATCH].astype(np.float32))
                out["q2"].append(q2[y:y + PATCH, x:x + PATCH].astype(np.float32))
                out["valid"].append(v.astype(bool))
                out["label"].append(int(row["grade_label"]))
                out["image_id"].append(iid)
    return {"rgb": np.stack(out["rgb"]), "label": np.array(out["label"], dtype=np.int64),
            "q1": np.stack(out["q1"]), "q2": np.stack(out["q2"]), "valid": np.stack(out["valid"]),
            "image_id": np.array(out["image_id"])}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--scale", type=float, required=True)
    args = ap.parse_args()
    manifest = pd.read_csv(os.path.join(ROOT, "data_manifests", "glas_manifest_stage3_finalized.csv"))
    train_imgs = sorted(manifest.loc[manifest.canonical_split == "train", "image_id"])
    inner, dev = stratified_inner_dev_split(train_imgs, manifest, test_size=0.2, seed=42)
    lists = {"train_inner": sorted(inner), "dev": sorted(dev),
             "testA": sorted(manifest.loc[manifest.canonical_split == "testA", "image_id"]),
             "testB": sorted(manifest.loc[manifest.canonical_split == "testB", "image_id"])}
    out_dir = os.path.join(ROOT, "results_v2", "stage29_context", f"cache_scale{args.scale:g}")
    for name, ids in lists.items():
        c = build(ids, manifest, args.scale)
        save_cache(c, os.path.join(out_dir, f"{name}.npz"))
        print(f"scale {args.scale}: {name}: {len(ids)} images, {len(c['label'])} patches")
