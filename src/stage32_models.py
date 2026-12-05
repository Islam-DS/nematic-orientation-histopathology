"""
STAGE 32 models (docs_v2/stage32_reviewer2_protocol.md).
- DilatedCompact: the compact baseline layout (two 5x5 equivariant blocks, one antialiased stride-2 pool,
  3x3 typed irrep(1,2) Q head, group-pooled linear classifier; 11,674 parameters as LRFn(n_pools=1)) with
  dilated convolutions, so the receptive field grows to about that of the proposed model while depth and
  parameter count stay those of the compact network. Dilation does not add parameters.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import escnn.nn as enn
from escnn import gspaces


class DilatedCompact(nn.Module):
    def __init__(self, d1=1, d2=1, d3=1, n_classes=2, c=8, in_channels=3):
        super().__init__()
        self.gspace = gspaces.flipRot2dOnR2(N=8)
        self.group = self.gspace.fibergroup
        self.input_type = enn.FieldType(self.gspace, in_channels * [self.gspace.trivial_repr])
        reg = enn.FieldType(self.gspace, c * [self.gspace.regular_repr])

        def conv(t_in, t_out, k, d):
            # escnn would otherwise raise the angular band limit with the dilated ring radii (more basis
            # elements, more parameters). Rescaling the radius in the default cutoff and the ring widths by d
            # gives exactly the undilated basis, so dilation changes only the receptive field.
            from escnn.nn.modules.conv.r2convolution import _manual_fco1
            fco = _manual_fco1(k // 2)
            n_rings = -(-k // 2)
            sigma = [0.005] + [0.6 * d] * (n_rings - 2) + [0.4 * d]
            return enn.R2Conv(t_in, t_out, kernel_size=k, padding=(k // 2) * d, dilation=d, bias=False,
                              frequencies_cutoff=lambda r, d=d: fco(r / d), sigma=sigma)

        def block(t_in, t_out, d):
            return enn.SequentialModule(conv(t_in, t_out, 5, d), enn.InnerBatchNorm(t_out), enn.ReLU(t_out, inplace=True))
        self._conv = conv

        self.b1 = block(self.input_type, reg, d1)
        self.p1 = enn.PointwiseAvgPoolAntialiased(reg, sigma=0.66, stride=2)
        self.b2 = block(reg, reg, d2)
        self.gpool = enn.GroupPooling(reg)
        self.classifier = nn.Linear(self.gpool.out_type.size, n_classes)
        self.q_out_type = enn.FieldType(self.gspace, [self.group.irrep(1, 2)])
        self.q_head = conv(reg, self.q_out_type, 3, d3)

    def forward(self, x, return_dense_q=True):
        H, W = x.shape[-2:]
        f = enn.GeometricTensor(x, self.input_type)
        shared = self.b2(self.p1(self.b1(f)))
        logits = self.classifier(self.gpool(shared).tensor.mean(dim=(2, 3)))
        q = self.q_head(shared).tensor
        if q.shape[-2:] != (H // 2, W // 2):
            q = F.interpolate(q, size=(H // 2, W // 2), mode="bilinear", align_corners=False)
        return (logits, q) if return_dense_q else logits


if __name__ == "__main__":
    import os, sys
    sys.path.insert(0, os.path.dirname(__file__))
    from stage29_context_models import receptive_field_px, n_params
    from stage30_models import LRFn
    from model3_typed_equivariant import Model3TypedEquivariant
    print("compact", n_params(Model3TypedEquivariant(n_classes=2, c1=8, c2=8)), receptive_field_px(Model3TypedEquivariant(n_classes=2, c1=8, c2=8)))
    print("LRF1", n_params(LRFn(n_pools=1)), receptive_field_px(LRFn(n_pools=1)))
    for d in [(1, 1, 1), (2, 6, 6), (3, 8, 8), (4, 10, 6), (2, 10, 8), (3, 9, 9)]:
        m = DilatedCompact(*d)
        print(d, n_params(m), receptive_field_px(m), receptive_field_px(m, size=256))
