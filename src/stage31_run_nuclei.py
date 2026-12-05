"""
STAGE 31 N runner (docs_v2/stage31_reviewer_protocol.md, N + addendum): PanNuke nuclei, downsampled 128 px
patches. Unchanged stage27 loop, hyperparameters and evaluation; the classification term is removed from the
loss (PanNuke has no benign/malignant label), so loss = masked Q MSE only.
Arms: N1 = compact equivariant (baseline network, RF 21 px), N2 = LRFn(2 pools, RF 53 px), N3 = Model3LRF (3 pools).
Usage: python stage31_run_nuclei.py --arm N1 --seed 42
"""
import argparse, os, sys
sys.path.insert(0, os.path.dirname(__file__))
import stage27_train_and_evaluate as s27
from stage29_context_models import Model3LRF
from stage30_models import LRFn

ROOT = os.path.join(os.path.dirname(__file__), "..")
OUT = os.path.join(ROOT, "results_v2", "stage31", "N_pannuke")
CACHE = os.path.join(OUT, "cache")
ARMS = {"N1": None, "N2": lambda: LRFn(n_pools=2), "N3": lambda: Model3LRF()}

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--arm", required=True, choices=sorted(ARMS)); ap.add_argument("--seed", type=int, required=True)
    a = ap.parse_args()
    if ARMS[a.arm] is not None:
        s27.Model3TypedEquivariant = lambda **kw: ARMS[a.arm]()
    _orig_loss = s27.total_loss

    def total_loss(logits, labels, q_dense, q1_t, q2_t, valid_t, lambda_Q=s27.LAMBDA_Q):
        _, L_class, L_Q = _orig_loss(logits, labels, q_dense, q1_t, q2_t, valid_t, lambda_Q)
        return L_Q, L_class.detach(), L_Q   # Q loss only; class term reported but not optimized

    s27.total_loss = total_loss
    sys.argv = [sys.argv[0], "--seed", str(a.seed), "--out_dir", os.path.join(OUT, a.arm, f"seed_{a.seed}"),
                "--train_cache", CACHE, "--eval_cache", CACHE, "--eval_single_split", os.path.join(CACHE, "held_out.npz")]
    s27.main()
