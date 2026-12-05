"""
STAGE 32 runner (docs_v2/stage32_reviewer2_protocol.md). Reuses stage27_train_and_evaluate UNCHANGED except
for the substituted model constructor and, for QO, the loss (Q term only; classification reported, not optimized).
Arms:
  DIL = DilatedCompact(2, 8, 8): compact layout, 11,674 parameters, receptive field 109 px; half scale (E1)
  Q4  = compact baseline network, quarter-scale input (E2)
  QO  = Model3LRF (proposed), half scale, Q loss only (E3)
Usage: python stage32_run.py --arm DIL --seed 42
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
import stage27_train_and_evaluate as s27
from stage29_context_models import Model3LRF
from stage32_models import DilatedCompact

ROOT = os.path.join(os.path.dirname(__file__), "..")
OUT = os.path.join(ROOT, "results_v2", "stage32")
HALF = os.path.join(ROOT, "results_v2", "stage29_context", "cache_scale0.5")
QUARTER = os.path.join(ROOT, "results_v2", "stage29_context", "cache_scale0.25")
ARMS = {  # factory (None = unchanged baseline network), cache, q_only
    "DIL": (lambda: DilatedCompact(2, 8, 8), HALF, False),
    "Q4": (None, QUARTER, False),
    "QO": (lambda: Model3LRF(), HALF, True),
}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=sorted(ARMS))
    ap.add_argument("--seed", type=int, required=True)
    a = ap.parse_args()
    factory, cache, q_only = ARMS[a.arm]
    if factory is not None:
        s27.Model3TypedEquivariant = lambda **kw: factory()
    if q_only:
        _orig_loss = s27.total_loss

        def total_loss(logits, labels, q_dense, q1_t, q2_t, valid_t, lambda_Q=s27.LAMBDA_Q):
            _, L_class, L_Q = _orig_loss(logits, labels, q_dense, q1_t, q2_t, valid_t, lambda_Q)
            return L_Q, L_class.detach(), L_Q

        s27.total_loss = total_loss
    sys.argv = [sys.argv[0], "--seed", str(a.seed), "--out_dir", os.path.join(OUT, a.arm, f"seed_{a.seed}"),
                "--train_cache", cache, "--eval_cache", cache]
    s27.main()
