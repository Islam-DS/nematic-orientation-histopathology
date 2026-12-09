"""
STAGE 29: large-receptive-field variants for the spatial-context diagnostic
(docs_v2/stage29_context_experiment_protocol.md).

Model3LRF: same typed D8 design as Model 3 (regular-representation blocks, typed D8.irrep(1,2) Q head,
GroupPooling classification head), but four equivariant blocks with three stride-2 antialiased pools,
giving a theoretical receptive field of about 120 px. The Q field (H/8) is bilinearly upsampled to H/2
so that the loss and the Stage 11/12 evaluation run on exactly the same grid as Model 3.

CNNLRF: the same layout with plain (non-equivariant) convolutions and a plain 2-channel Q output.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import escnn.nn as enn
from escnn import gspaces


class Model3LRF(nn.Module):
    def __init__(self, n_classes=2, c=8, in_channels=3):
        super().__init__()
        self.gspace = gspaces.flipRot2dOnR2(N=8)
        self.group = self.gspace.fibergroup
        assert self.group.order() == 16
        self.input_type = enn.FieldType(self.gspace, in_channels * [self.gspace.trivial_repr])
        reg = enn.FieldType(self.gspace, c * [self.gspace.regular_repr])

        def block(t_in, t_out):
            return enn.SequentialModule(
                enn.R2Conv(t_in, t_out, kernel_size=5, padding=2, bias=False),
                enn.InnerBatchNorm(t_out),
                enn.ReLU(t_out, inplace=True),
            )

        self.b1 = block(self.input_type, reg)
        self.p1 = enn.PointwiseAvgPoolAntialiased(reg, sigma=0.66, stride=2)
        self.b2 = block(reg, reg)
        self.p2 = enn.PointwiseAvgPoolAntialiased(reg, sigma=0.66, stride=2)
        self.b3 = block(reg, reg)
        self.p3 = enn.PointwiseAvgPoolAntialiased(reg, sigma=0.66, stride=2)
        self.b4 = block(reg, reg)

        self.gpool = enn.GroupPooling(reg)
        self.classifier = nn.Linear(self.gpool.out_type.size, n_classes)

        self.nematic_irrep = self.group.irrep(1, 2)
        assert self.nematic_irrep.size == 2
        self.q_out_type = enn.FieldType(self.gspace, [self.nematic_irrep])
        self.q_head = enn.R2Conv(reg, self.q_out_type, kernel_size=3, padding=1, bias=False)

    def forward(self, x, return_dense_q=True):
        H, W = x.shape[-2:]
        f = enn.GeometricTensor(x, self.input_type)
        f = self.p1(self.b1(f))
        f = self.p2(self.b2(f))
        f = self.p3(self.b3(f))
        shared = self.b4(f)
        logits = self.classifier(self.gpool(shared).tensor.mean(dim=(2, 3)))
        q = self.q_head(shared).tensor
        # rank-2 field: bilinear upsampling acts identically on q1 and q2 per location, so the typed
        # transformation law of each value is preserved; only the spatial grid changes.
        q = F.interpolate(q, size=(H // 2, W // 2), mode="bilinear", align_corners=False)
        if return_dense_q:
            return logits, q
        return logits


class CNNLRF(nn.Module):
    def __init__(self, n_classes=2, width=32, in_channels=3):
        super().__init__()

        def block(cin, cout):
            return nn.Sequential(nn.Conv2d(cin, cout, 5, padding=2, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))

        self.b1, self.b2, self.b3, self.b4 = block(in_channels, width), block(width, width), block(width, width), block(width, width)
        self.pool = nn.AvgPool2d(2)
        self.classifier = nn.Linear(width, n_classes)
        self.q_head = nn.Conv2d(width, 2, 3, padding=1, bias=False)

    def forward(self, x, return_dense_q=True):
        H, W = x.shape[-2:]
        f = self.pool(self.b1(x))
        f = self.pool(self.b2(f))
        f = self.pool(self.b3(f))
        shared = self.b4(f)
        logits = self.classifier(shared.mean(dim=(2, 3)))
        q = F.interpolate(self.q_head(shared), size=(H // 2, W // 2), mode="bilinear", align_corners=False)
        if return_dense_q:
            return logits, q
        return logits


def n_params(m):
    return sum(p.numel() for p in m.parameters())


def receptive_field_px(model, size=128, device="cpu"):
    """Empirical receptive field of the centre output cell: gradient of the centre Q value w.r.t. input."""
    model = model.to(device).eval()
    g0 = torch.Generator().manual_seed(1)
    x = torch.rand(1, 3, size, size, generator=g0).to(device).requires_grad_(True)
    _, q = model(x)
    cy, cx = q.shape[-2] // 2, q.shape[-1] // 2
    q[0, :, cy, cx].abs().sum().backward()
    g = x.grad.abs().sum(dim=(0, 1))
    ys, xs = torch.nonzero(g > g.max() * 1e-6, as_tuple=True)
    return int(ys.max() - ys.min() + 1), int(xs.max() - xs.min() + 1)


if __name__ == "__main__":
    import sys, os
    sys.path.insert(0, os.path.dirname(__file__))
    from model3_typed_equivariant import Model3TypedEquivariant
    torch.manual_seed(0)
    for name, m in [("Model3", Model3TypedEquivariant(n_classes=2, c1=8, c2=8)), ("Model3LRF", Model3LRF()), ("CNNLRF", CNNLRF())]:
        for mod in m.modules():
            if isinstance(mod, (nn.BatchNorm2d,)):
                mod.eval()
        print(name, "params", n_params(m), "receptive field (h, w) px", receptive_field_px(m))
    # equivariance check of the LRF typed head under a 90-degree rotation (exact for D8)
    m = Model3LRF().eval()
    x = torch.randn(2, 3, 128, 128)
    with torch.no_grad():
        _, q = m(x)
        _, qr = m(torch.rot90(x, 1, dims=(2, 3)))
    # q (q1,q2) of a rank-2 field rotates by 2*90 = 180 degrees: (q1,q2) -> (-q1,-q2), grid rotated
    expected = -torch.rot90(q, 1, dims=(2, 3))
    print("90-degree typed equivariance max abs err:", float((qr - expected).abs().max()), "scale", float(q.abs().max()))
