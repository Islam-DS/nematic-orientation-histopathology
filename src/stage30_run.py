"""
STAGE 30 runner (docs_v2/stage30_strengthening_protocol.md). Reuses stage27_train_and_evaluate UNCHANGED
except for the substituted model constructor and, for the augmentation arms, an exact D4 augmentation of
TRAINING batches only (dev and held-out data are never augmented).
Arms:
  A1  = CNNLRF width 32, half scale, D4 augmentation
  A2  = CNNLRF width 21 (parameter-matched), half scale, D4 augmentation
  R1, R2, R4 = LRFn with 1, 2, 4 pools, half scale (receptive-field sweep; R3 = Stage 29 C3)
  PD  = Model3LRF (C3), half scale, patient-disjoint partition
Usage: python stage30_run.py --arm A1 --seed 42
"""
import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(__file__))
import stage27_train_and_evaluate as s27
from stage29_context_models import Model3LRF, CNNLRF
from stage30_models import LRFn, d4_augment

ROOT = os.path.join(os.path.dirname(__file__), "..")
OUT = os.path.join(ROOT, "results_v2", "stage30")
HALF = os.path.join(ROOT, "results_v2", "stage29_context", "cache_scale0.5")
PD = os.path.join(OUT, "cache_pd_scale0.5")
ARMS = {  # factory, train cache, eval cache, single eval split, augment
    "A1": (lambda: CNNLRF(width=32), HALF, HALF, None, True),
    "A2": (lambda: CNNLRF(width=21), HALF, HALF, None, True),
    "R1": (lambda: LRFn(n_pools=1), HALF, HALF, None, False),
    "R2": (lambda: LRFn(n_pools=2), HALF, HALF, None, False),
    "R4": (lambda: LRFn(n_pools=4), HALF, HALF, None, False),
    "PD": (lambda: Model3LRF(), PD, PD, os.path.join(PD, "held_out.npz"), False),
}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=sorted(ARMS))
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--skip_training", action="store_true")
    a = ap.parse_args()
    factory, tr, ev, single, augment = ARMS[a.arm]
    s27.Model3TypedEquivariant = lambda **kw: factory()  # model substitution

    if augment:
        _orig_load, _orig_tt = s27.load_cache, s27.to_tensors
        train_ref = {}
        gen = torch.Generator().manual_seed(a.seed + 1000)

        def load_cache(path):
            d = _orig_load(path)
            if os.path.basename(path) == "train_inner.npz":
                train_ref["arrs"] = d
            return d

        def to_tensors(arrs, device, idx=None):
            x, labels, q1, q2, valid = _orig_tt(arrs, device, idx=idx)
            if arrs is train_ref.get("arrs") and idx is not None:
                x, q1, q2, valid = d4_augment(x, q1, q2, valid, gen)
            return x, labels, q1, q2, valid

        _orig_train = s27.train_one

        def train_one(*args, **kw):  # augmentation only during training, not in post-training train-set metrics
            res = _orig_train(*args, **kw)
            train_ref.clear()
            return res

        s27.load_cache, s27.to_tensors, s27.train_one = load_cache, to_tensors, train_one

    out_dir = os.path.join(OUT, a.arm, f"seed_{a.seed}")
    argv = [sys.argv[0], "--seed", str(a.seed), "--out_dir", out_dir, "--train_cache", tr, "--eval_cache", ev]
    if single:
        argv += ["--eval_single_split", single]
    if a.skip_training:
        argv += ["--skip_training"]
    sys.argv = argv
    s27.main()
