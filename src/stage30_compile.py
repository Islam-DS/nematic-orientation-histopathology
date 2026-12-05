"""STAGE 30: compile every Stage 30 result (docs_v2/stage30_strengthening_protocol.md) into CSV/JSON tables
and the receptive-field-sweep figure. Reads results only; no training, no tuning."""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(__file__))
from stage29_context_models import Model3LRF, receptive_field_px, n_params
from stage30_models import LRFn

ROOT = os.path.join(os.path.dirname(__file__), "..")
S27 = os.path.join(ROOT, "results_v2", "stage27_robustness")
S29 = os.path.join(ROOT, "results_v2", "stage29_context")
S30 = os.path.join(ROOT, "results_v2", "stage30")
OUT = os.path.join(S30, "compiled")


def row(path, arm, split="pooled"):
    r = json.load(open(path))
    p = r["criteria_A_B_C"][split]["metrics"]
    A = p["A_angular_correspondence"]["glass_delta"]; B = p["B_order_magnitude_correlation"]["pearson_r"]
    C = p["C_tensor_similarity"]["glass_delta"]
    out = {"arm": arm, "seed": r["seed"], "A_delta": A, "B_r": B, "C_delta": C, "ABC_all_met": bool(A >= 0.5 and B >= 0.30 and C >= 0.5)}
    if "criterion_D" in r:
        out["D_angles_passed"] = r["criterion_D"]["n_angles_passed"]
    if "classification" in r:
        c = r["classification"]
        out["AUROC"] = c.get("eval_pooled", c).get("auroc", c.get("eval_auroc"))
    return out


def summarise(df):
    g = df.groupby("arm", sort=False)
    s = g.agg(n_seeds=("seed", "count"), A_mean=("A_delta", "mean"), A_sd=("A_delta", "std"), A_min=("A_delta", "min"),
              B_mean=("B_r", "mean"), B_sd=("B_r", "std"), B_min=("B_r", "min"),
              C_mean=("C_delta", "mean"), C_sd=("C_delta", "std"), C_min=("C_delta", "min"),
              seeds_meeting_ABC=("ABC_all_met", "sum")).reset_index()
    if "AUROC" in df:
        s = s.merge(g.agg(AUROC_mean=("AUROC", "mean"), AUROC_sd=("AUROC", "std")).reset_index(), on="arm")
    return s


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    pd.set_option("display.width", 250)
    rows = [row(f, "M3") for f in sorted(glob.glob(os.path.join(S27, "multi_seed", "seed_*", "evaluation_results.json")))]
    for arm in ("C1", "C2", "C3", "C4"):
        rows += [row(f, arm) for f in sorted(glob.glob(os.path.join(S29, arm, "seed_*", "evaluation_results.json")))]
    for arm in ("A1", "A2"):
        rows += [row(f, arm) for f in sorted(glob.glob(os.path.join(S30, arm, "seed_*", "evaluation_results.json")))]
    for f in sorted(glob.glob(os.path.join(S30, "E6_segmentation", "seed_*", "evaluation_results.json"))):
        r = row(f, "SEG"); r["dice"] = json.load(open(f))["mean_dice_half_scale"]; rows.append(r)
    main = pd.DataFrame(rows)
    main.to_csv(os.path.join(OUT, "E1_E3_E6_all_runs.csv"), index=False)
    sm = summarise(main)
    if "dice" in main:
        sm = sm.merge(main.groupby("arm").dice.mean().rename("dice_mean").reset_index(), on="arm", how="left")
    sm.to_csv(os.path.join(OUT, "E1_E3_E6_summary.csv"), index=False)
    print(main.round(3).to_string(index=False)); print(); print(sm.round(3).to_string(index=False)); print()

    # E4 patient-disjoint
    pd_rows = [row(f, "PD_C3", "held_out") for f in sorted(glob.glob(os.path.join(S30, "PD", "seed_*", "evaluation_results.json")))]
    ref = row(os.path.join(S27, "patient_sensitivity", "model_run", "evaluation_results.json"), "PD_M3_stage27", "held_out")
    pdf = pd.DataFrame(pd_rows + [ref])
    pdf.to_csv(os.path.join(OUT, "E4_patient_disjoint.csv"), index=False)
    print(pdf.round(3).to_string(index=False)); print(summarise(pdf).round(3).to_string(index=False)); print()

    # E5 receptive-field sweep (R3 = C3 seeds 42/11/22)
    rf_rows = []
    for n, arm, base in ((1, "R1", S30), (2, "R2", S30), (3, "C3", S29), (4, "R4", S30)):
        m = LRFn(n_pools=n) if n != 3 else Model3LRF()
        rf = receptive_field_px(m, size=256)[0]
        for s in (42, 11, 22):
            f = os.path.join(base, arm, f"seed_{s}", "evaluation_results.json")
            if os.path.isfile(f):
                r = row(f, f"pools={n}"); r.update({"n_pools": n, "rf_input_px": rf, "rf_native_px": 2 * rf, "n_params": n_params(m)}); rf_rows.append(r)
    rfd = pd.DataFrame(rf_rows)
    rfd.to_csv(os.path.join(OUT, "E5_rf_sweep.csv"), index=False)
    rfs = rfd.groupby(["n_pools", "rf_input_px", "rf_native_px", "n_params"]).agg(
        A_mean=("A_delta", "mean"), A_sd=("A_delta", "std"), B_mean=("B_r", "mean"), B_sd=("B_r", "std"),
        C_mean=("C_delta", "mean"), C_sd=("C_delta", "std"), seeds_meeting_ABC=("ABC_all_met", "sum"),
        AUROC_mean=("AUROC", "mean")).reset_index()
    rfs.to_csv(os.path.join(OUT, "E5_rf_sweep_summary.csv"), index=False)
    print(rfd.round(3).to_string(index=False)); print(rfs.round(3).to_string(index=False)); print()

    # E2 parity summary
    par = json.load(open(os.path.join(S30, "E2_parity", "parity_C3.json")))
    prow = []
    for s, d in par.items():
        if not s.isdigit():
            continue
        for name, v in d.items():
            e = {r["angle_deg"]: r["model_error_mean"] for r in v["per_angle"]}
            prow.append({"seed": int(s), "readout": name, "err90": e[90], "err180": e.get(180), "n_angles_passed": v["n_angles_passed"]})
    ptab = pd.DataFrame(prow)
    ptab.to_csv(os.path.join(OUT, "E2_parity.csv"), index=False)
    print(ptab.groupby("readout").agg(err90_mean=("err90", "mean"), err90_sd=("err90", "std"), err180_mean=("err180", "mean"),
                                       passed_mean=("n_angles_passed", "mean")).round(5).to_string()); print()

    # figure: RF sweep
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(10, 3.0))
    for a, (k, lab, thr) in zip(ax, (("A_delta", "Angular Glass's $\\Delta$ (A)", 0.5), ("B_r", "Order-magnitude $r$ (B)", 0.30),
                                    ("C_delta", "Tensor Glass's $\\Delta$ (C)", 0.5))):
        for _, g in rfd.groupby("n_pools"):
            a.scatter(g.rf_native_px, g[k], color="0.55", s=14, zorder=2)
        a.errorbar(rfs.rf_native_px, rfs[k.split("_")[0] + "_mean"], yerr=rfs[k.split("_")[0] + "_sd"], color="#1f5fa8", marker="o", capsize=3, zorder=3)
        a.axhline(thr, ls="--", color="#b03030", lw=1)
        a.set_xscale("log", base=2); a.set_xlabel("Receptive field (native px)"); a.set_title(lab, fontsize=10)
        for _, r in rfs.iterrows():
            a.annotate(f"{int(r.n_pools)}", (r.rf_native_px, r[k.split('_')[0] + '_mean']), textcoords="offset points", xytext=(4, 4), fontsize=7)
    plt.tight_layout()
    for ext in ("pdf", "png"):
        plt.savefig(os.path.join(OUT, f"fig_rf_sweep.{ext}"), dpi=300)
    print("done")
