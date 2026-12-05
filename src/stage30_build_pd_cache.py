"""
STAGE 30 E4: half-scale patch cache of the Stage 27 patient-disjoint partition. Same image lists and
inner/dev rule as stage27_build_patient_disjoint_cache.py; same scale-0.5 construction as
stage29_build_scaled_cache.py. Writes results_v2/stage30/cache_pd_scale0.5/{train_inner,dev,held_out}.npz.
"""
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from stage27_build_patch_cache import stratified_inner_dev_split, save_cache
from stage29_build_scaled_cache import build

ROOT = os.path.join(os.path.dirname(__file__), "..")
PS = os.path.join(ROOT, "results_v2", "stage27_robustness", "patient_sensitivity", "glas_manifest_patient_disjoint.csv")
OUT = os.path.join(ROOT, "results_v2", "stage30", "cache_pd_scale0.5")

if __name__ == "__main__":
    m = pd.read_csv(PS)
    train_ids = sorted(m.loc[m.patient_disjoint_group == "train", "image_id"])
    held_ids = sorted(m.loc[m.patient_disjoint_group == "held_out", "image_id"])
    inner, dev = stratified_inner_dev_split(train_ids, m, test_size=0.2, seed=42)
    for name, ids in (("train_inner", sorted(inner)), ("dev", sorted(dev)), ("held_out", held_ids)):
        c = build(ids, m, 0.5)
        save_cache(c, os.path.join(OUT, f"{name}.npz"))
        print(f"PD scale 0.5: {name}: {len(ids)} images, {len(c['label'])} patches")
