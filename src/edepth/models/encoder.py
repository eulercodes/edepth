"""ViT encoder that exposes four intermediate feature maps (+ [CLS] readout tokens).

v1 registered forward hooks on ``blocks.N`` and ran the whole classification
model; here we use timm's ``forward_intermediates`` API instead.  That gives
us:

* no hooks (nothing to leak or clean up in ``__del__``),
* arbitrary input resolution (``dynamic_img_size`` interpolates the position
  embeddings; the grid size is whatever the input implies, not a constructor
  constant),
* the feature maps already reshaped to ``(B, C, h, w)``.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import timm
import torch
from torch import nn


def default_out_indices(depth: int) -> tuple[int, int, int, int]:
    """Four evenly spaced block indices ending at the last block (12 -> 2,5,8,11)."""
    if depth < 4:
        raise ValueError(f"encoder needs at least 4 blocks, got {depth}")
    return tuple(depth * i // 4 - 1 for i in range(1, 5))  # type: ignore[return-value]


class ViTEncoder(nn.Module):
    """Wraps a timm ViT / DINOv2 and returns ``[(feature_map, cls_token)] * 4``."""

    def __init__(
        self,
        name: str = "vit_small_patch14_dinov2",
        pretrained: bool = True,
        out_indices: Sequence[int] | None = None,
        drop_path_rate: float = 0.0,
    ) -> None:
        super().__init__()
        net: Any = timm.create_model(
            name,
            pretrained=pretrained,
            num_classes=0,  # drop the classification head
            dynamic_img_size=True,
            drop_path_rate=drop_path_rate,
        )
        self.net = net
        if not hasattr(net, "forward_intermediates") or not hasattr(net, "blocks"):
            raise ValueError(f"'{name}' is not a timm ViT-style model with forward_intermediates")

        depth = len(net.blocks)
        idx = tuple(out_indices) if out_indices is not None else default_out_indices(depth)
        if len(set(idx)) != 4 or list(idx) != sorted(idx) or idx[0] < 0 or idx[-1] >= depth:
            raise ValueError(
                f"out_indices must be 4 strictly increasing indices in [0, {depth - 1}], got {idx}"
            )
        self.out_indices: tuple[int, ...] = idx
        # Blocks after the last tapped one would never receive gradients (breaks DDP and wastes
        # compute), so drop them.
        net.blocks = net.blocks[: idx[-1] + 1]

        self.embed_dim: int = net.embed_dim
        self.patch_size: int = int(net.patch_embed.patch_size[0])
        self.frozen = False

    def set_frozen(self, frozen: bool) -> None:
        """Run the encoder under ``no_grad`` (cheap warm-up of a freshly initialised decoder).

        Parameters keep ``requires_grad=True`` on purpose so DDP's reducer stays valid when the
        encoder is thawed later.
        """
        self.frozen = frozen

    def forward(self, x: torch.Tensor) -> list[tuple[torch.Tensor, torch.Tensor]]:
        if x.shape[-2] % self.patch_size or x.shape[-1] % self.patch_size:
            raise ValueError(
                f"input {tuple(x.shape[-2:])} must be a multiple of patch size {self.patch_size}"
            )
        with torch.set_grad_enabled(torch.is_grad_enabled() and not self.frozen):
            outs = self.net.forward_intermediates(
                x,
                indices=list(self.out_indices),
                return_prefix_tokens=True,
                norm=True,
                output_fmt="NCHW",
                intermediates_only=True,
            )
        result = []
        for feat, prefix in outs:
            # prefix: (B, num_prefix_tokens, C); the first one is [CLS] when present.
            cls = prefix[:, 0] if prefix.shape[1] > 0 else feat.mean(dim=(2, 3))
            result.append((feat, cls))
        return result
