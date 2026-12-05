"""
STAGE 30 models (docs_v2/stage30_strengthening_protocol.md).
- LRFn: generalization of stage29 Model3LRF to n_pools stride-2 antialiased pools (n_pools + 1 equivariant
  blocks). n_pools = 3 builds exactly the Model3LRF module sequence.
- UNetSeg: small plain U-Net for the segmentation-based baseline (E6), binary gland logit at input resolution.
- d4_augment: exact D4 augmentation of a training batch, including the rank-2 target.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import escnn.nn as enn
from escnn import gspaces


class LRFn(nn.Module):
    def __init__(self, n_pools=3, n_classes=2, c=8, in_channels=3):
        super().__init__()
        self.gspace = gspaces.flipRot2dOnR2(N=8)
        self.group = self.gspace.fibergroup
        self.input_type = enn.FieldType(self.gspace, in_channels * [self.gspace.trivial_repr])
        reg = enn.FieldType(self.gspace, c * [self.gspace.regular_repr])

        def block(t_in, t_out):
            return enn.SequentialModule(enn.R2Conv(t_in, t_out, kernel_size=5, padding=2, bias=False),
                                        enn.InnerBatchNorm(t_out), enn.ReLU(t_out, inplace=True))

        self.blocks = nn.ModuleList()
        self.pools = nn.ModuleList()
        t = self.input_type
        for _ in range(n_pools):
            self.blocks.append(block(t, reg)); t = reg
            self.pools.append(enn.PointwiseAvgPoolAntialiased(reg, sigma=0.66, stride=2))
        self.last = block(reg, reg)
        self.gpool = enn.GroupPooling(reg)
        self.classifier = nn.Linear(self.gpool.out_type.size, n_classes)
        self.q_out_type = enn.FieldType(self.gspace, [self.group.irrep(1, 2)])
        self.q_head = enn.R2Conv(reg, self.q_out_type, kernel_size=3, padding=1, bias=False)

    def forward(self, x, return_dense_q=True):
        H, W = x.shape[-2:]
        f = enn.GeometricTensor(x, self.input_type)
        for b, p in zip(self.blocks, self.pools):
            f = p(b(f))
        shared = self.last(f)
        logits = self.classifier(self.gpool(shared).tensor.mean(dim=(2, 3)))
        q = F.interpolate(self.q_head(shared).tensor, size=(H // 2, W // 2), mode="bilinear", align_corners=False)
        return (logits, q) if return_dense_q else logits


class UNetSeg(nn.Module):
    def __init__(self, width=16):
        super().__init__()

        def cb(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                                 nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))
        w = width
        self.e1, self.e2, self.e3, self.e4 = cb(3, w), cb(w, 2 * w), cb(2 * w, 4 * w), cb(4 * w, 8 * w)
        self.d3, self.d2, self.d1 = cb(12 * w, 4 * w), cb(6 * w, 2 * w), cb(3 * w, w)
        self.out = nn.Conv2d(w, 1, 1)

    def forward(self, x):
        e1 = self.e1(x); e2 = self.e2(F.max_pool2d(e1, 2)); e3 = self.e3(F.max_pool2d(e2, 2)); e4 = self.e4(F.max_pool2d(e3, 2))
        up = lambda a, b: torch.cat([F.interpolate(a, size=b.shape[-2:], mode="bilinear", align_corners=False), b], 1)
        d3 = self.d3(up(e4, e3)); d2 = self.d2(up(d3, e2)); d1 = self.d1(up(d2, e1))
        return self.out(d1)[:, 0]


def d4_augment(x, q1, q2, valid, gen):
    """Per-sample exact D4 transform. x: (N,3,H,W); q1,q2,valid: (N,H,W). Rotation by k*90 deg multiplies
    (q1,q2) by (-1)^k (rank-2 field rotates by 2*alpha); a mirror flips the sign of q2. Square patches."""
    n = x.shape[0]
    ks = torch.randint(0, 4, (n,), generator=gen).tolist()
    fl = torch.randint(0, 2, (n,), generator=gen).tolist()
    xs, a1, a2, vs = [], [], [], []
    for i in range(n):
        xi, q1i, q2i, vi = x[i], q1[i], q2[i], valid[i]
        if fl[i]:
            xi, q1i, q2i, vi = xi.flip(-1), q1i.flip(-1), -q2i.flip(-1), vi.flip(-1)
        k = ks[i]
        if k:
            xi, q1i, q2i, vi = (torch.rot90(xi, k, (-2, -1)), torch.rot90(q1i, k, (-2, -1)),
                                torch.rot90(q2i, k, (-2, -1)), torch.rot90(vi, k, (-2, -1)))
            if k % 2:
                q1i, q2i = -q1i, -q2i
        xs.append(xi); a1.append(q1i); a2.append(q2i); vs.append(vi)
    return torch.stack(xs), torch.stack(a1), torch.stack(a2), torch.stack(vs)
