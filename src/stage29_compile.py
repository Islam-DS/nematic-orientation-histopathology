"""STAGE 29: compile all arm x seed results into a table (JSON + CSV + console), against the protocol's
decision rule (docs_v2/stage29_context_experiment_protocol.md). Includes the frozen Model 3 reference
(Stage 27 multi-seed runs for seeds 42/11/22 where available)."""
import glob
import json
import os

import numpy as np
import pandas as pd

ROOT = os.path.join(os.path.dirname(__file__), "..")
S29 = os.path.join(ROOT, "results_v2", "stage29_context")
ARMS = {"C1": "Model 3, scale 0.5", "C2": "Model3-LRF, scale 1.0", "C3": "Model3-LRF, scale 0.5", "C4": "CNN-LRF, scale 0.5"}


def row_from(path, arm, label):
    r = json.load(open(path))
    p = r["criteria_A_B_C"]["pooled"]["metrics"]
    A = p["A_angular_correspondence"]["glass_delta"]
    B = p["B_order_magnitude_correlation"]["pearson_r"]
    C = p["C_tensor_similarity"]["glass_delta"]
    return {"arm": arm, "description": label, "seed": r["seed"], "n_patches": r["criteria_A_B_C"]["pooled"]["n_patches_valid"],
            "A_delta": A, "B_r": B, "C_delta": C,
            "A_met": A >= 0.5, "B_met": B >= 0.30, "C_met": C >= 0.5,
            "D_angles_passed": r["criterion_D"]["n_angles_passed"], "AUROC": r["classification"]["eval_pooled"]["auroc"]}


rows = []
for f in sorted(glob.glob(os.path.join(ROOT, "results_v2", "stage27_robustness", "multi_seed", "seed_*", "evaluation_results.json"))):
    rows.append(row_from(f, "M3", "Model 3, scale 1.0 (Stage 27 reference)"))
for arm, lab in ARMS.items():
    for f in sorted(glob.glob(os.path.join(S29, arm, "seed_*", "evaluation_results.json"))):
        rows.append(row_from(f, arm, lab))
df = pd.DataFrame(rows)
df["ABC_all_met"] = df.A_met & df.B_met & df.C_met
summ = df.groupby(["arm", "description"]).agg(n_seeds=("seed", "count"), A_mean=("A_delta", "mean"), A_sd=("A_delta", "std"),
                                              B_mean=("B_r", "mean"), B_sd=("B_r", "std"), C_mean=("C_delta", "mean"), C_sd=("C_delta", "std"),
                                              D_mean=("D_angles_passed", "mean"), seeds_meeting_ABC=("ABC_all_met", "sum"),
                                              AUROC_mean=("AUROC", "mean")).reset_index()
summ["meets_rule_(>=2_of_3)"] = summ.seeds_meeting_ABC >= 2
os.makedirs(S29, exist_ok=True)
df.to_csv(os.path.join(S29, "stage29_all_runs.csv"), index=False)
summ.to_csv(os.path.join(S29, "stage29_summary.csv"), index=False)
pd.set_option("display.width", 220)
print(df.round(4).to_string(index=False))
print()
print(summ.round(4).to_string(index=False))
