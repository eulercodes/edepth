"""Dense Prediction Transformer (DPT) decoder.

Reference: Ranftl, Bochkovskiy, Koltun - *Vision Transformers for Dense Prediction*, ICCV 2021.

Pipeline (what v1 claimed to implement but did not)::

    token maps (all stride p)  --Reassemble-->  4 maps at strides p/4, p/2, p, 2p
                               --RefineNet-style fusion (coarse -> fine, 2x up each)-->
                               --head: conv, resize to *input* resolution, conv-ReLU-conv-->  (B,1,H,W)

The essential difference to v1 is the *Reassemble* step: a ViT keeps one single
resolution in every layer, so the multi-scale pyramid a convolutional decoder
needs has to be created explicitly by resampling.  v1 skipped this and fused
four identical 14x14 maps, ending with a 14x14 prediction for a 224x224 image.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn.functional as F
from torch import nn


class Reassemble(nn.Module):
    """Token map -> feature map at ``scale`` x the patch grid (4, 2, 1 or 0.5)."""

    def __init__(self, in_ch: int, out_ch: int, scale: float, readout: str = "project") -> None:
        super().__init__()
        if readout not in ("project", "add", "ignore"):
            raise ValueError(f"unknown readout {readout!r}")
        self.readout = readout
        if readout == "project":  # DPT default: concat [CLS] to every token, MLP back to C
            self.readout_proj = nn.Sequential(nn.Linear(2 * in_ch, in_ch), nn.GELU())
        self.project = nn.Conv2d(in_ch, out_ch, kernel_size=1)

        if scale == 4:
            self.resample: nn.Module = nn.ConvTranspose2d(out_ch, out_ch, 4, stride=4)
        elif scale == 2:
            self.resample = nn.ConvTranspose2d(out_ch, out_ch, 2, stride=2)
        elif scale == 1:
            self.resample = nn.Identity()
        elif scale == 0.5:
            self.resample = nn.Conv2d(out_ch, out_ch, 3, stride=2, padding=1)
        else:
            raise ValueError(f"unsupported scale {scale}")

    def forward(self, feat: torch.Tensor, cls: torch.Tensor) -> torch.Tensor:
        b, c, h, w = feat.shape
        if self.readout == "project":
            tokens = feat.flatten(2).transpose(1, 2)  # (B, hw, C)
            tokens = torch.cat([tokens, cls[:, None, :].expand(-1, h * w, -1)], dim=-1)
            feat = self.readout_proj(tokens).transpose(1, 2).reshape(b, c, h, w)
        elif self.readout == "add":
            feat = feat + cls[:, :, None, None]
        return self.resample(self.project(feat))


class ResidualConvUnit(nn.Module):
    """ReLU-conv3x3-(BN)-ReLU-conv3x3-(BN) with an identity skip (RefineNet)."""

    def __init__(self, ch: int, use_bn: bool) -> None:
        super().__init__()
        self.act = nn.ReLU(inplace=False)  # in-place would corrupt the skip connection
        self.conv1 = nn.Conv2d(ch, ch, 3, padding=1, bias=not use_bn)
        self.conv2 = nn.Conv2d(ch, ch, 3, padding=1, bias=not use_bn)
        self.bn1 = nn.BatchNorm2d(ch) if use_bn else nn.Identity()
        self.bn2 = nn.BatchNorm2d(ch) if use_bn else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.bn1(self.conv1(self.act(x)))
        out = self.bn2(self.conv2(self.act(out)))
        return out + x


class FusionBlock(nn.Module):
    """Merge the (already upsampled) coarser path with a skip, then upsample."""

    def __init__(self, ch: int, use_bn: bool, has_skip: bool = True) -> None:
        super().__init__()
        self.rcu_skip = ResidualConvUnit(ch, use_bn) if has_skip else None
        self.rcu_out = ResidualConvUnit(ch, use_bn)
        self.out_conv = nn.Conv2d(ch, ch, 1)

    def forward(
        self,
        x: torch.Tensor,
        skip: torch.Tensor | None = None,
        size: tuple[int, int] | None = None,
    ) -> torch.Tensor:
        if skip is not None:
            if self.rcu_skip is None:
                raise ValueError("this FusionBlock was built without a skip branch")
            x = x + self.rcu_skip(skip)
        x = self.rcu_out(x)
        if size is None:
            x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        else:  # explicit target size keeps odd grids (e.g. 37 -> 19 -> 37) exactly aligned
            x = F.interpolate(x, size=size, mode="bilinear", align_corners=False)
        return self.out_conv(x)


class DPTDecoder(nn.Module):
    """Four token maps (+ [CLS]) -> one-channel logit map at the requested output size."""

    def __init__(
        self,
        in_dim: int,
        features: int = 64,
        out_channels: Sequence[int] = (48, 96, 192, 384),
        readout: str = "project",
        use_bn: bool = False,
    ) -> None:
        super().__init__()
        if len(out_channels) != 4:
            raise ValueError("out_channels needs 4 entries")
        scales = (4, 2, 1, 0.5)
        self.reassemble = nn.ModuleList(
            Reassemble(in_dim, oc, s, readout) for oc, s in zip(out_channels, scales)
        )
        # 3x3 conv to the common fusion width (no bias: followed by residual units)
        self.to_common = nn.ModuleList(
            nn.Conv2d(oc, features, 3, padding=1, bias=False) for oc in out_channels
        )
        self.fusion = nn.ModuleList(
            [
                FusionBlock(features, use_bn, has_skip=(i != 3))  # deepest block has no skip
                for i in range(4)
            ]
        )
        self.head1 = nn.Conv2d(features, features // 2, 3, padding=1)
        self.head2 = nn.Conv2d(features // 2, 32, 3, padding=1)
        self.head3 = nn.Conv2d(32, 1, 1)

    def forward(
        self, feats: list[tuple[torch.Tensor, torch.Tensor]], out_size: tuple[int, int]
    ) -> torch.Tensor:
        if len(feats) != 4:
            raise ValueError(f"expected 4 feature maps, got {len(feats)}")
        l1, l2, l3, l4 = (
            conv(reasm(f, c)) for (f, c), reasm, conv in zip(feats, self.reassemble, self.to_common)
        )
        # coarse -> fine; every block upsamples to the size of the next skip
        p4 = self.fusion[3](l4, size=l3.shape[-2:])
        p3 = self.fusion[2](p4, l3, size=l2.shape[-2:])
        p2 = self.fusion[1](p3, l2, size=l1.shape[-2:])
        p1 = self.fusion[0](p2, l1)

        x = self.head1(p1)
        x = F.interpolate(x, size=out_size, mode="bilinear", align_corners=False)
        x = F.relu(self.head2(x))
        return self.head3(x)  # raw logits; the activation depends on relative/metric mode
