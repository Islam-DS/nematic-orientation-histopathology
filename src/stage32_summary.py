"""STAGE 32: per-seed and per-arm summary of DIL, Q4, QO (criteria A-C, D, AUROC)."""
import json, glob, os, csv
import numpy as np
OUT = os.path.join(os.path.dirname(__file__), "..", "results_v2", "stage32")
rows, summ = [], {}
for f in sorted(glob.glob(os.path.join(OUT, "*", "seed_*", "evaluation_results.json"))):
    p = os.path.normpath(f).split(os.sep); arm, seed = p[-3], int(p[-2].split("_")[1])
    d = json.load(open(f)); m = d["criteria_A_B_C"]["pooled"]["metrics"]
    A = m["A_angular_correspondence"]["glass_delta"]; B = m["B_order_magnitude_correlation"]["pearson_r"]; C = m["C_tensor_similarity"]["glass_delta"]
    rows.append({"arm": arm, "seed": seed, "A": A, "B": B, "C": C, "D_n_passed": d["criterion_D"]["n_angles_passed"],
                 "auroc": d["classification"]["eval_pooled"]["auroc"], "n": d["criteria_A_B_C"]["pooled"]["n_patches_valid"],
                 "meets_ABC": bool(A >= .5 and B >= .3 and C >= .5)})
for r in rows: print(r)
for arm in sorted({r["arm"] for r in rows}):
    rr = [r for r in rows if r["arm"] == arm]; a = np.array([[r["A"], r["B"], r["C"]] for r in rr])
    summ[arm] = {"n": len(rr), "mean": a.mean(0).tolist(), "sd": a.std(0, ddof=1).tolist(), "n_meet_ABC": sum(r["meets_ABC"] for r in rr),
                 "auroc_mean": float(np.mean([r["auroc"] for r in rr if r["auroc"] is not None]))}
    print(arm, summ[arm])
with open(os.path.join(OUT, "stage32_runs.csv"), "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
json.dump(summ, open(os.path.join(OUT, "stage32_summary.json"), "w"), indent=2)
