"""STAGE 31 (supplement to B2): exact 90-degree rotation test (torch.rot90, no interpolation) on the 1235
held-out half-scale patches, for the proposed model (C3), the ResNet-18 baseline (B2) and the augmented plain
CNNs (A1, A2), all seeds.
Primary readout (as Criteria A-C): mean predicted Q over the reference-valid cells of the patch; the
prediction for the rotated patch is rotated back to the original frame (torch.rot90 of the field) before
averaging, and its rank-2 value is mapped by (q1, q2) -> (-q1, -q2). Input 128 px.
Secondary readout (exactness, Stage 30 E2): geometric centre of the output grid, input 128 and 121 px.
Reported: angular discrepancy (degrees, mod 180) between the rotated and unrotated predictions, and the
relative tensor error."""
import glob, os, sys
import numpy as np, pandas as pd, torch
sys.path.insert(0, os.path.dirname(__file__))
import stage27_train_and_evaluate as s27
from stage29_context_models import Model3LRF, CNNLRF
from stage31_models import ResNetQ

R = os.path.join(os.path.dirname(__file__), "..", "results_v2")
C = os.path.join(R, "stage29_context", "cache_scale0.5")
OUT = os.path.join(R, "stage31", "B2_rot90")


def geo(q):
    H, W = q.shape[-2:]
    ys = [H // 2] if H % 2 else [H // 2 - 1, H // 2]; xs = [W // 2] if W % 2 else [W // 2 - 1, W // 2]
    return q[:, :, ys][:, :, :, xs].mean(dim=(2, 3))


def compare(a, b):
    """a: unrotated readout, b: rotated readout already mapped back (expected equal to a)."""
    rel = np.linalg.norm(b - a, axis=1) / (np.linalg.norm(a, axis=1) + 1e-8)
    d = np.abs(0.5 * np.arctan2(b[:, 1], b[:, 0]) - 0.5 * np.arctan2(a[:, 1], a[:, 0])) % np.pi
    d = np.degrees(np.minimum(d, np.pi - d))
    return {"rel_err_median": float(np.median(rel)), "angle_disc_median_deg": float(np.median(d)), "angle_disc_mean_deg": float(d.mean())}


if __name__ == "__main__":
    arrs = [s27.load_cache(os.path.join(C, f"{s}.npz")) for s in ("testA", "testB")]
    rgb = np.concatenate([a["rgb"] for a in arrs]).astype(np.float32) / 255.0
    valid = torch.from_numpy(np.concatenate([a["valid"] for a in arrs]))[:, None].float()
    vd = torch.nn.functional.max_pool2d(valid, 2)[:, 0] > 0  # same 2x2 downsampling as the evaluation
    rows = []
    for name, fac, pat in (("C3", Model3LRF, os.path.join(R, "stage29_context", "C3")),
                           ("B2", lambda: ResNetQ(pretrained=False), os.path.join(R, "stage31", "B2")),
                           ("A1", lambda: CNNLRF(width=32), os.path.join(R, "stage30", "A1")),
                           ("A2", lambda: CNNLRF(width=21), os.path.join(R, "stage30", "A2"))):
        for ck in sorted(glob.glob(os.path.join(pat, "seed_*", "checkpoints", "checkpoint_final.pt"))):
            m = fac().cuda().eval(); m.load_state_dict(torch.load(ck, map_location="cuda")); seed = int(ck.split("seed_")[1].split(os.sep)[0])
            # primary: valid-cell mean, 128 px
            a, b = [], []
            with torch.no_grad():
                for i in range(0, len(rgb), 64):
                    x = torch.from_numpy(rgb[i:i + 64]).permute(0, 3, 1, 2).cuda()
                    q0 = m(x)[1].cpu(); qr = -torch.rot90(m(torch.rot90(x, 1, (2, 3)))[1].cpu(), -1, (2, 3))
                    v = vd[i:i + 64][:, None].float()
                    a.append((q0 * v).sum(dim=(2, 3)) / v.sum(dim=(2, 3)).clamp(min=1)); b.append((qr * v).sum(dim=(2, 3)) / v.sum(dim=(2, 3)).clamp(min=1))
            r = compare(torch.cat(a).numpy(), torch.cat(b).numpy()); r.update({"model": name, "seed": seed, "readout": "valid_mean", "input_px": 128}); rows.append(r)
            # secondary: geometric centre at 128 and 121 px
            for size in (128, 121):
                o = (128 - size) // 2; a, b = [], []
                with torch.no_grad():
                    for i in range(0, len(rgb), 64):
                        x = torch.from_numpy(rgb[i:i + 64, o:o + size, o:o + size]).permute(0, 3, 1, 2).cuda()
                        a.append(geo(m(x)[1]).cpu()); b.append(-geo(m(torch.rot90(x, 1, (2, 3)))[1]).cpu())
                r = compare(torch.cat(a).numpy(), torch.cat(b).numpy()); r.update({"model": name, "seed": seed, "readout": "geometric_centre", "input_px": size}); rows.append(r)
            print("done", name, seed)
    df = pd.DataFrame(rows); os.makedirs(OUT, exist_ok=True); df.to_csv(os.path.join(OUT, "rot90_compare.csv"), index=False)
    s = df.groupby(["model", "readout", "input_px"])[["rel_err_median", "angle_disc_median_deg", "angle_disc_mean_deg"]].agg(["mean", "std"])
    s.to_csv(os.path.join(OUT, "rot90_summary.csv")); print(s.round(4).to_string())
