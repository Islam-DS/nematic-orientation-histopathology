"""Check that the streamed CRAG computation in stage29_crag_c3.py reproduces the frozen Stage 17
image-level pooled result for the frozen Model 3 checkpoint at native scale (expected Delta = -0.0797,
r = -0.0937 per the manuscript)."""
import os, sys, numpy as np, torch
sys.path.insert(0, os.path.dirname(__file__))
import stage29_crag_c3 as c
from model3_typed_equivariant import Model3TypedEquivariant
from stage11_geometric_validation import compute_full_metrics
c.SCALE = 1.0
dev = "cuda" if torch.cuda.is_available() else "cpu"
m = Model3TypedEquivariant().to(dev).eval()
m.load_state_dict(torch.load(os.path.join(c.ROOT, "results_v2", "model3", "checkpoints", "checkpoint_final.pt"), map_location=dev))
ip, it = [], []
for s in ("train", "test"):
    for iid in sorted(f[:-4] for f in os.listdir(c.FIELDS) if f.startswith(s + "_")):
        P = c.image_patches(s, iid)
        if P is None: continue
        pm = []
        for j in range(0, len(P["rgb"]), 64):
            pm += c.patch_means(m, {k: v[j:j + 64] for k, v in P.items()}, dev)
        if pm:
            pm = np.array(pm); ip.append(pm[:, :2].mean(0)); it.append(pm[:, 2:].mean(0))
ip, it = np.array(ip), np.array(it)
Sp, php = c.to_S_phi(ip[:, 0], ip[:, 1]); St, pht = c.to_S_phi(it[:, 0], it[:, 1])
r = compute_full_metrics(Sp, php, St, pht, seed=3)
print("n_images", len(ip), "A", r["A_angular_correspondence"]["glass_delta"], "r", r["B_order_magnitude_correlation"]["pearson_r"])
