"""
STAGE 32 A7 + A6 (docs_v2/stage32_reviewer2_protocol.md).
A7: exact lattice transformations for the proposed model C3 (5 seeds) on the 1235 held-out half-scale
patches: rotations by 90/180/270 degrees and horizontal/vertical flips (no interpolation). The rank-2 law
maps (q1, q2) -> (-1)^k (q1, q2) for a rotation by k*90 degrees and (q1, q2) -> (q1, -q2) for an axis flip.
Readouts: valid-cell mean at 128 px (field transformed back), geometric centre at 128 and 121 px.
A6: parameters, multiply-accumulates for one 128 px patch (torch FlopCounterMode, MAC = FLOP/2), GPU time per
patch at batch 64 (mean of 50 timed runs after 10 warm-up runs) and peak GPU memory, models in eval mode.
"""
import glob
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.flop_counter import FlopCounterMode

sys.path.insert(0, os.path.dirname(__file__))
import stage27_train_and_evaluate as s27
from stage29_context_models import Model3LRF, CNNLRF, n_params
from stage30_models import UNetSeg
from stage31_models import ResNetQ
from model3_typed_equivariant import Model3TypedEquivariant
from stage31_rot90_compare import geo, compare

R = os.path.join(os.path.dirname(__file__), "..", "results_v2")
C = os.path.join(R, "stage29_context", "cache_scale0.5")
OUT = os.path.join(R, "stage32")

T = {"rot90": (lambda x: torch.rot90(x, 1, (2, 3)), lambda q: -torch.rot90(q, -1, (2, 3)), lambda v: -v),
     "rot180": (lambda x: torch.rot90(x, 2, (2, 3)), lambda q: torch.rot90(q, -2, (2, 3)), lambda v: v),
     "rot270": (lambda x: torch.rot90(x, 3, (2, 3)), lambda q: -torch.rot90(q, -3, (2, 3)), lambda v: -v),
     "flip_h": (lambda x: torch.flip(x, (3,)), lambda q: torch.flip(q, (3,)) * torch.tensor([1., -1.]).view(1, 2, 1, 1),
                lambda v: v * torch.tensor([1., -1.])),
     "flip_v": (lambda x: torch.flip(x, (2,)), lambda q: torch.flip(q, (2,)) * torch.tensor([1., -1.]).view(1, 2, 1, 1),
                lambda v: v * torch.tensor([1., -1.]))}


def exact_transforms():
    arrs = [s27.load_cache(os.path.join(C, f"{s}.npz")) for s in ("testA", "testB")]
    rgb = np.concatenate([a["rgb"] for a in arrs]).astype(np.float32) / 255.0
    valid = torch.from_numpy(np.concatenate([a["valid"] for a in arrs]))[:, None].float()
    vd = F.max_pool2d(valid, 2)[:, 0] > 0
    rows = []
    for ck in sorted(glob.glob(os.path.join(R, "stage29_context", "C3", "seed_*", "checkpoints", "checkpoint_final.pt"))):
        seed = int(ck.split("seed_")[1].split(os.sep)[0])
        m = Model3LRF().cuda().eval(); m.load_state_dict(torch.load(ck, map_location="cuda"))
        for tname, (tx, back_field, back_vec) in T.items():
            a, b = [], []
            with torch.no_grad():
                for i in range(0, len(rgb), 64):
                    x = torch.from_numpy(rgb[i:i + 64]).permute(0, 3, 1, 2).cuda()
                    q0 = m(x)[1].cpu(); qt = back_field(m(tx(x))[1].cpu())
                    v = vd[i:i + 64][:, None].float()
                    a.append((q0 * v).sum(dim=(2, 3)) / v.sum(dim=(2, 3)).clamp(min=1)); b.append((qt * v).sum(dim=(2, 3)) / v.sum(dim=(2, 3)).clamp(min=1))
            r = compare(torch.cat(a).numpy(), torch.cat(b).numpy()); r.update({"seed": seed, "transform": tname, "readout": "valid_mean", "input_px": 128}); rows.append(r)
            for size in (128, 121):
                o = (128 - size) // 2; a, b = [], []
                with torch.no_grad():
                    for i in range(0, len(rgb), 64):
                        x = torch.from_numpy(rgb[i:i + 64, o:o + size, o:o + size]).permute(0, 3, 1, 2).cuda()
                        a.append(geo(m(x)[1]).cpu()); b.append(back_vec(geo(m(tx(x))[1]).cpu()))
                r = compare(torch.cat(a).numpy(), torch.cat(b).numpy()); r.update({"seed": seed, "transform": tname, "readout": "geometric_centre", "input_px": size}); rows.append(r)
        print("done C3", seed)
    df = pd.DataFrame(rows); df.to_csv(os.path.join(OUT, "A7_exact_transforms.csv"), index=False)
    s = df.groupby(["transform", "readout", "input_px"])[["rel_err_median", "angle_disc_median_deg"]].agg(["mean", "std"])
    s.to_csv(os.path.join(OUT, "A7_exact_transforms_summary.csv")); print(s.round(4).to_string())


def cost():
    models = {"M3 compact": lambda: Model3TypedEquivariant(n_classes=2, c1=8, c2=8), "C3 proposed": lambda: Model3LRF(),
              "A1 plain CNN": lambda: CNNLRF(width=32), "A2 plain CNN": lambda: CNNLRF(width=21),
              "B2 ResNet-18": lambda: ResNetQ(pretrained=False), "SEG U-Net": lambda: UNetSeg()}
    rows = []
    for name, fac in models.items():
        m = fac().cuda().eval()
        x1 = torch.rand(1, 3, 128, 128, device="cuda")
        with torch.no_grad():
            m(x1)  # escnn: expand filters once
            with FlopCounterMode(display=False) as fc:
                m(x1)
        macs = fc.get_total_flops() / 2
        x = torch.rand(64, 3, 128, 128, device="cuda")
        torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize()
        with torch.no_grad():
            for _ in range(10):
                m(x)
            torch.cuda.synchronize(); t0 = time.perf_counter()
            for _ in range(50):
                m(x)
            torch.cuda.synchronize(); dt = (time.perf_counter() - t0) / 50 / 64
        rows.append({"model": name, "params": n_params(m), "GMAC_per_patch": macs / 1e9, "ms_per_patch": dt * 1e3,
                     "peak_mem_MB_batch64": torch.cuda.max_memory_allocated() / 1e6})
        print(rows[-1]); del m; torch.cuda.empty_cache()
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "A6_cost.csv"), index=False)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    exact_transforms()
    cost()
