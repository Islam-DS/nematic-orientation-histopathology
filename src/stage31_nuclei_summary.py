"""STAGE 31 N: per-seed and per-arm summary of the PanNuke nuclei runs (criteria A-C, D) and predictions P1, P2."""
import json, glob, os, csv
import numpy as np
ROOT = os.path.join(os.path.dirname(__file__), "..")
OUT = os.path.join(ROOT, "results_v2", "stage31", "N_pannuke")
rows, res = [], {}
for f in sorted(glob.glob(os.path.join(OUT, "N*", "seed_*", "evaluation_results.json"))):
    parts = os.path.normpath(f).split(os.sep); arm, seed = parts[-3], int(parts[-2].split("_")[1])
    d = json.load(open(f)); m = d["criteria_A_B_C"]["pooled"]["metrics"]
    A = m["A_angular_correspondence"]["glass_delta"]; B = m["B_order_magnitude_correlation"]["pearson_r"]; C = m["C_tensor_similarity"]["glass_delta"]
    ok = A >= 0.5 and B >= 0.3 and C >= 0.5
    rows.append({"arm": arm, "seed": seed, "A": A, "B": B, "C": C, "D_n_passed": d["criterion_D"]["n_angles_passed"],
                 "n_patches_valid": d["criteria_A_B_C"]["pooled"]["n_patches_valid"], "meets_ABC": ok})
    res.setdefault(arm, []).append((A, B, C, ok))
for r in rows: print(r)
summ = {}
for k, v in sorted(res.items()):
    a = np.array([x[:3] for x in v])
    summ[k] = {"n": len(v), "mean": a.mean(0).tolist(), "sd": a.std(0, ddof=1).tolist(), "n_meet_ABC": int(sum(x[3] for x in v))}
    print(k, summ[k])
p1 = summ["N1"]["n_meet_ABC"] > summ["N1"]["n"] / 2
dC = summ["N3"]["mean"][2] - summ["N1"]["mean"][2]
summ["P1_holds"] = bool(p1); summ["P2_delta_C_N3_minus_N1"] = dC; summ["P2_holds"] = bool(dC < 0.2)
print("P1", p1, "P2 dC", round(dC, 3), dC < 0.2)
with open(os.path.join(OUT, "nuclei_runs.csv"), "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
json.dump(summ, open(os.path.join(OUT, "nuclei_summary.json"), "w"), indent=2)
