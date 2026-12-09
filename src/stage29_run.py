"""
STAGE 29 runner (docs_v2/stage29_context_experiment_protocol.md). Reuses stage27_train_and_evaluate
UNCHANGED (training loop, hyperparameters, Criteria A-C, Criterion D, frozen thresholds), substituting
only the model constructor. Arms:
  C1 = Model 3 at scale 0.5;  C2 = Model3LRF at scale 1.0;  C3 = Model3LRF at scale 0.5;  C4 = CNNLRF at scale 0.5
Usage: python stage29_run.py --arm C3 --seed 42
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
import stage27_train_and_evaluate as s27
from model3_typed_equivariant import Model3TypedEquivariant
from stage29_context_models import Model3LRF, CNNLRF

ROOT = os.path.join(os.path.dirname(__file__), "..")
OUT = os.path.join(ROOT, "results_v2", "stage29_context")
ARMS = {
    "C1": (lambda: Model3TypedEquivariant(n_classes=2, c1=8, c2=8), "cache_scale0.5"),
    "C2": (lambda: Model3LRF(), None),  # None = frozen canonical scale-1 cache
    "C3": (lambda: Model3LRF(), "cache_scale0.5"),
    "C4": (lambda: CNNLRF(), "cache_scale0.5"),
}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=sorted(ARMS))
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--skip_training", action="store_true")
    a = ap.parse_args()
    factory, cache = ARMS[a.arm]
    s27.Model3TypedEquivariant = lambda **kw: factory()  # only substitution
    cache_dir = os.path.join(OUT, cache) if cache else s27.FROZEN_CACHE
    out_dir = os.path.join(OUT, a.arm, f"seed_{a.seed}")
    sys.argv = [sys.argv[0], "--seed", str(a.seed), "--out_dir", out_dir,
                "--train_cache", cache_dir, "--eval_cache", cache_dir] + (["--skip_training"] if a.skip_training else [])
    s27.main()
