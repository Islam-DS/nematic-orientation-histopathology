"""
STAGE 29 arm P (docs_v2/stage29_context_experiment_protocol.md, addendum): re-run the unchanged
Stage 12 / Stage 27 Criterion D procedure on the FROZEN Model 3 checkpoint, with every held-out patch
centre-cropped from 128 px to 127 px (odd size: subsampling grid stays centred under rotation).
Also re-runs it at 128 px with the same code, as the matched reference. Frozen thresholds, read-only.
"""
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
import stage27_train_and_evaluate as s27
from model3_typed_equivariant import Model3TypedEquivariant

ROOT = os.path.join(os.path.dirname(__file__), "..")
OUT = os.path.join(ROOT, "results_v2", "stage29_context", "P_parity")

if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    device = sys.argv[1] if len(sys.argv) > 1 else "cpu"
    with open(s27.THRESHOLDS_PATH) as f:
        thr = {int(k): float(v) for k, v in json.load(f)["criteria"]["D_rotation_consistency"]["threshold_primary"]["local_thresholds"].items()}
    m = Model3TypedEquivariant(n_classes=2, c1=8, c2=8).to(device).eval()
    m.load_state_dict(torch.load(os.path.join(ROOT, "results_v2", "model3", "checkpoints", "checkpoint_final.pt"), map_location=device))
    A = s27.load_cache(os.path.join(s27.FROZEN_CACHE, "testA.npz"))
    B = s27.load_cache(os.path.join(s27.FROZEN_CACHE, "testB.npz"))
    rgb128 = np.concatenate([A["rgb"], B["rgb"]], axis=0)
    rgb127 = rgb128[:, :127, :127]  # same patch, last row/column removed
    rgb125 = rgb128[:, 1:126, 1:126]  # centred 125 px crop: odd input and odd (63) output grid
    res = {}
    for name, rgb in (("128px", rgb128), ("127px", rgb127), ("125px", rgb125)):
        d = s27.evaluate_criterion_D(m, rgb, device, thr)
        res[name] = d
        print(name, "angles passed", d["n_angles_passed"], "of 9",
              [(r["angle_deg"], round(r["model_error_mean"], 4)) for r in d["per_angle"]])
    with open(os.path.join(OUT, "parity_criterion_D.json"), "w") as f:
        json.dump(res, f, indent=2)
