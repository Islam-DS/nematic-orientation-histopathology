"""
STAGE 30 E2 (docs_v2/stage30_strengthening_protocol.md): centred-grid rotation test for the context-matched
model (Model3LRF, Stage 29 C3 checkpoints).
  --search : on RANDOM inputs only (no held-out data), centre-pixel 90-degree error of the frozen C3 seed-42
             checkpoint for input sizes 113..128; writes size_search.json.
  --eval   : Stage 12 Criterion D procedure (unchanged, frozen thresholds) on the held-out half-scale patches at
             128 px and centre-cropped to the chosen size, for every available C3 seed.
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
import stage27_train_and_evaluate as s27
from stage29_context_models import Model3LRF
from nematic_math import rotate_Q_analytic

ROOT = os.path.join(os.path.dirname(__file__), "..")
S29 = os.path.join(ROOT, "results_v2", "stage29_context")
OUT = os.path.join(ROOT, "results_v2", "stage30", "E2_parity")


def load(seed, device):
    m = Model3LRF().to(device).eval()
    m.load_state_dict(torch.load(os.path.join(S29, "C3", f"seed_{seed}", "checkpoints", "checkpoint_final.pt"), map_location=device))
    return m


@torch.no_grad()
def centre_err90(m, size, device, n=16):
    g = torch.Generator().manual_seed(0)
    x = torch.rand(n, 3, size, size, generator=g).to(device)
    _, q = m(x)
    _, qr = m(torch.rot90(x, 1, (2, 3)))
    cy, cx = q.shape[-2] // 2, q.shape[-1] // 2
    q0 = q[:, :, cy, cx].cpu().numpy(); q1 = qr[:, :, cy, cx].cpu().numpy()
    exp = np.stack(rotate_Q_analytic(q0[:, 0], q0[:, 1], np.pi / 2), -1)
    return float((np.linalg.norm(q1 - exp, axis=1) / (np.linalg.norm(exp, axis=1) + 1e-8)).mean()), list(q.shape[-2:])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--search", action="store_true")
    ap.add_argument("--eval", action="store_true")
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    if a.search:
        m = load(42, a.device)
        rows = []
        for size in range(113, 129):
            e, og = centre_err90(m, size, a.device)
            rows.append({"input_px": size, "output_grid": og, "centre_err_90": e})
            print(size, og, round(e, 6))
        exact = [r["input_px"] for r in rows if r["centre_err_90"] < 1e-3]
        chosen = max(exact) if exact else None
        json.dump({"rows": rows, "exact_sizes": exact, "chosen": chosen}, open(os.path.join(OUT, "size_search.json"), "w"), indent=2)
        print("exact sizes:", exact, "chosen:", chosen)
    if a.eval:
        chosen = json.load(open(os.path.join(OUT, "size_search.json")))["chosen"]
        with open(s27.THRESHOLDS_PATH) as f:
            thr = {int(k): float(v) for k, v in json.load(f)["criteria"]["D_rotation_consistency"]["threshold_primary"]["local_thresholds"].items()}
        A = s27.load_cache(os.path.join(S29, "cache_scale0.5", "testA.npz"))
        B = s27.load_cache(os.path.join(S29, "cache_scale0.5", "testB.npz"))
        rgb128 = np.concatenate([A["rgb"], B["rgb"]], axis=0)
        off = (128 - chosen) // 2
        rgbc = rgb128[:, off:off + chosen, off:off + chosen]
        res = {"chosen_px": chosen, "crop_offset": off}
        orig_readout = s27.batched_center_pixel_q

        @torch.no_grad()
        def geo_readout(model, rgb_float_batch, device, batch_size=64):
            """value at the geometric centre of the output grid (protocol E2 addendum)"""
            out = np.empty((rgb_float_batch.shape[0], 2), dtype=np.float32)
            for i in range(0, rgb_float_batch.shape[0], batch_size):
                x = torch.from_numpy(rgb_float_batch[i:i + batch_size]).permute(0, 3, 1, 2).to(device)
                _, q = model(x)
                H, W = q.shape[-2:]
                ys = [H // 2] if H % 2 else [H // 2 - 1, H // 2]
                xs = [W // 2] if W % 2 else [W // 2 - 1, W // 2]
                out[i:i + batch_size] = q[:, :, ys][:, :, :, xs].mean(dim=(2, 3)).cpu().numpy()
            return out

        for seed in (42, 11, 22, 33, 55):
            if not os.path.isfile(os.path.join(S29, "C3", f"seed_{seed}", "checkpoints", "checkpoint_final.pt")):
                continue
            m = load(seed, a.device)
            res[str(seed)] = {}
            for name, rgb, readout in (("128px_centre_pixel", rgb128, orig_readout), ("128px_geometric_centre", rgb128, geo_readout),
                                       (f"{chosen}px_geometric_centre", rgbc, geo_readout)):
                s27.batched_center_pixel_q = readout
                d = s27.evaluate_criterion_D(m, rgb, a.device, thr)
                res[str(seed)][name] = d
                e90 = [r["model_error_mean"] for r in d["per_angle"] if r["angle_deg"] == 90][0]
                print(seed, name, "passed", d["n_angles_passed"], "err90", round(e90, 5))
            json.dump(res, open(os.path.join(OUT, "parity_C3.json"), "w"), indent=2)
