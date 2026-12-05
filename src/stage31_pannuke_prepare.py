"""
STAGE 31 N (docs_v2/stage31_reviewer_protocol.md, N addendum): PanNuke nuclei.
  --convert : for each official fold zip, extract images.npy / masks.npy (float64) to a temporary folder,
              convert to uint8 RGB + int32 instance map (union of the five nucleus-class channels, ids made
              unique per channel), save data/PanNuke/fold_<k>.npz, delete the temporary files.
  --cache   : reference field per image with the UNCHANGED anatomy_targets construction at native (40x)
              resolution; downsample by 2 (2x2 area mean for RGB, every second pixel for q1/q2/valid) to
              128 x 128; keep a patch if >= 10% of its cells are valid. Fold 1 -> train_inner, fold 2 -> dev,
              fold 3 -> held_out (results_v2/stage31/N_pannuke/cache). Also writes the nucleus size summary
              (major-axis extent 4*sqrt(lambda1) of valid instances, fold 1, as for glands in Stage 28).
"""
import argparse
import json
import os
import shutil
import sys
import zipfile

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from anatomy_targets import analyze_glands, build_full_image_field

ROOT = os.path.join(os.path.dirname(__file__), "..")
DATA = os.path.join(ROOT, "data", "PanNuke")
OUT = os.path.join(ROOT, "results_v2", "stage31", "N_pannuke")
CACHE = os.path.join(OUT, "cache")
SPLIT = {1: "train_inner", 2: "dev", 3: "held_out"}


def convert(k):
    dst = os.path.join(DATA, f"fold_{k}.npz")
    if os.path.isfile(dst):
        print("exists", dst); return
    tmp = os.path.join(DATA, f"tmp_{k}"); os.makedirs(tmp, exist_ok=True)
    with zipfile.ZipFile(os.path.join(DATA, f"fold_{k}.zip")) as z:
        names = {os.path.basename(n): n for n in z.namelist() if n.endswith(".npy")}
        print(k, sorted(names))
        paths = {}
        for want in ("images.npy", "masks.npy", "types.npy"):
            with z.open(names[want]) as src, open(os.path.join(tmp, want), "wb") as out:
                shutil.copyfileobj(src, out, 1 << 24)
            paths[want] = os.path.join(tmp, want)
    imgs = np.load(paths["images.npy"], mmap_mode="r"); masks = np.load(paths["masks.npy"], mmap_mode="r")
    types = np.load(paths["types.npy"])
    print("shapes", imgs.shape, imgs.dtype, masks.shape, masks.dtype)
    n = imgs.shape[0]
    rgb = np.empty((n, 256, 256, 3), np.uint8); inst = np.zeros((n, 256, 256), np.int32)
    for i in range(n):
        rgb[i] = np.clip(np.rint(imgs[i]), 0, 255).astype(np.uint8)
        m = np.asarray(masks[i])
        lab = np.zeros((256, 256), np.int32)
        for c in range(5):  # channels 0-4: nucleus classes with instance ids; channel 5: background
            ch = m[..., c].astype(np.int64)
            sel = ch > 0
            lab[sel] = (ch[sel] + (c + 1) * 100000).astype(np.int32)
        inst[i] = lab
    del imgs, masks, m
    import gc; gc.collect()  # release the Windows memory maps before deleting the temporary files
    np.savez_compressed(dst, rgb=rgb, inst=inst, types=types)
    shutil.rmtree(tmp, ignore_errors=True)
    print("saved", dst, n)


def build_cache():
    os.makedirs(CACHE, exist_ok=True)
    sizes, summary = [], {}
    for k, split in SPLIT.items():
        d = np.load(os.path.join(DATA, f"fold_{k}.npz"))
        rgb_all, inst_all, types = d["rgb"], d["inst"], d["types"]
        out = {"rgb": [], "label": [], "q1": [], "q2": [], "valid": [], "image_id": [], "tissue": []}
        n_inst = 0
        for i in range(len(rgb_all)):
            lab = inst_all[i]
            props = analyze_glands(lab)
            fld = build_full_image_field(lab, props)
            n_inst += len(props)
            if k == 1:
                sizes += [4 * np.sqrt(max(p["lambda1"], 0)) for p in props if p.get("lambda1") is not None and not p["too_small"]
                          and not p["border_truncated"] and p.get("S_cov") is not None and p["S_cov"] >= 0.15]
            v = fld["valid"][::2, ::2]
            if v.mean() < 0.10:
                continue
            out["rgb"].append(rgb_all[i].reshape(128, 2, 128, 2, 3).mean(axis=(1, 3)).round().astype(np.uint8))
            out["q1"].append(fld["q1"][::2, ::2].astype(np.float32)); out["q2"].append(fld["q2"][::2, ::2].astype(np.float32))
            out["valid"].append(v.astype(bool)); out["label"].append(0); out["image_id"].append(f"f{k}_{i:04d}"); out["tissue"].append(str(types[i]))
        arr = {key: np.stack(val) if key in ("rgb", "q1", "q2", "valid") else np.array(val) for key, val in out.items()}
        arr["label"] = arr["label"].astype(np.int64)
        np.savez(os.path.join(CACHE, f"{split}.npz"), **arr)
        summary[split] = {"fold": k, "n_images": int(len(rgb_all)), "n_patches_kept": int(len(arr["label"])), "n_instances": int(n_inst)}
        print(split, summary[split])
    sizes = np.array(sizes)
    summary["nucleus_major_axis_extent_fold1"] = {"n_valid_instances": int(len(sizes)), "median_native_px": float(np.median(sizes)),
                                                  "p25": float(np.percentile(sizes, 25)), "p75": float(np.percentile(sizes, 75)),
                                                  "p90": float(np.percentile(sizes, 90)), "median_half_scale_px": float(np.median(sizes) / 2)}
    json.dump(summary, open(os.path.join(OUT, "cache_summary.json"), "w"), indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--convert", action="store_true"); ap.add_argument("--cache", action="store_true")
    a = ap.parse_args()
    if a.convert:
        for k in (1, 2, 3):
            convert(k)
    if a.cache:
        build_cache()
