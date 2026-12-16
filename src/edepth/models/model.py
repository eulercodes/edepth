"""The edepth network: ViT/DINOv2 encoder + DPT decoder + mode-dependent output."""

from __future__ import annotations

import math
import os
from dataclasses import replace
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from ..config import MODEL_PRESETS, ModelConfig, config_from_dict, config_to_dict
from .decoder import DPTDecoder
from .encoder import ViTEncoder

CHECKPOINT_FORMAT = "edepth-v2"


def _round_up(value: int, multiple: int) -> int:
    return int(math.ceil(value / multiple) * multiple)


class edepth(nn.Module):
    """Monocular depth estimator.

    ``forward`` maps an ImageNet-normalised ``(B, 3, H, W)`` batch of *any* size to a
    ``(B, 1, H, W)`` map:

    * ``mode="relative"``: non-negative affine-invariant **disparity** (larger = closer).
    * ``mode="metric"``: depth in **metres**, bounded to ``[min_depth, max_depth]``.
    """

    def __init__(self, config: ModelConfig | None = None, **overrides: Any) -> None:
        super().__init__()
        cfg = config or ModelConfig()
        if overrides:
            cfg = replace(cfg, **overrides)
        self.config = cfg
        self.encoder = ViTEncoder(
            cfg.encoder,
            pretrained=cfg.pretrained,
            out_indices=cfg.out_indices,
            drop_path_rate=cfg.drop_path_rate,
        )
        self.decoder = DPTDecoder(
            in_dim=self.encoder.embed_dim,
            features=cfg.features,
            out_channels=cfg.out_channels,
            readout=cfg.readout,
            use_bn=cfg.use_bn,
        )
        self._init_decoder()

    # ------------------------------------------------------------------ build
    @classmethod
    def from_preset(cls, name: str = "s", **overrides: Any) -> edepth:
        """``edepth.from_preset("b", mode="metric", max_depth=10.0)``."""
        key = name.lower().removeprefix("edepth-")
        if key not in MODEL_PRESETS:
            raise ValueError(f"unknown preset {name!r}; available: {sorted(MODEL_PRESETS)}")
        return cls(ModelConfig(**{**MODEL_PRESETS[key], **overrides}))

    def _init_decoder(self) -> None:
        """Keep PyTorch's default init for the decoder body, but make the *output* start tame.

        With residual fusion units and no normalisation, a He-style init lets the logits grow to
        the hundreds at initialisation: a sigmoid-bounded metric head then saturates immediately
        (no gradient), and a relative head starts with a huge dynamic range.  So the last layer
        starts small: logits ~ 0 -> metric depth starts mid-range, relative disparity starts ~1.
        """
        head = self.decoder.head3
        with torch.no_grad():
            head.weight.mul_(0.1)
            assert head.bias is not None
            head.bias.fill_(1.0 if self.config.mode == "relative" else 0.0)

    # ---------------------------------------------------------------- forward
    @property
    def patch_size(self) -> int:
        return self.encoder.patch_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4 or x.shape[1] != 3:
            raise ValueError(f"expected (B, 3, H, W) input, got {tuple(x.shape)}")
        h, w = x.shape[-2:]
        p = self.patch_size
        hp, wp = _round_up(h, p), _round_up(w, p)
        resized = (hp, wp) != (h, w)
        if resized:  # ViTs need H, W multiples of the patch size
            x = F.interpolate(x, size=(hp, wp), mode="bilinear", align_corners=False)
        logits = self.decoder(self.encoder(x), out_size=(hp, wp))
        out = self._activate(logits.float())
        if resized:
            out = F.interpolate(out, size=(h, w), mode="bilinear", align_corners=False)
        return out

    def _activate(self, logits: torch.Tensor) -> torch.Tensor:
        cfg = self.config
        if cfg.mode == "relative":
            return F.relu(logits)  # DPT / MiDaS convention
        s = torch.sigmoid(logits)
        if cfg.depth_param == "log":  # log-uniform range: constant relative precision
            lo, hi = math.log(cfg.min_depth), math.log(cfg.max_depth)
            return torch.exp(lo + (hi - lo) * s)
        return cfg.min_depth + (cfg.max_depth - cfg.min_depth) * s

    @torch.no_grad()
    def predict(
        self,
        images: torch.Tensor,
        input_size: int | None = None,
        flip_tta: bool = False,
    ) -> torch.Tensor:
        """Inference helper returning a map at the *original* resolution.

        ``input_size``: resize so the shorter side equals this value (keeping the aspect ratio,
        snapped to the patch grid) before the forward pass.  518 is the DINOv2 pre-training size.
        ``flip_tta``: average with the prediction of the horizontally flipped input.  (Only the
        horizontal flip is a valid depth-preserving transform; v1's rotations / vertical flips
        feed the network out-of-distribution scenes and corrupt the average.)
        """
        was_training = self.training
        self.eval()
        try:
            h, w = images.shape[-2:]
            x = images
            if input_size is not None:
                scale = input_size / min(h, w)
                size = (
                    _round_up(round(h * scale), self.patch_size),
                    _round_up(round(w * scale), self.patch_size),
                )
                x = F.interpolate(images, size=size, mode="bilinear", align_corners=False)
            out = self(x)
            if flip_tta:
                out = 0.5 * (out + self(x.flip(-1)).flip(-1))
            if out.shape[-2:] != (h, w):
                out = F.interpolate(out, size=(h, w), mode="bilinear", align_corners=False)
            return out
        finally:
            self.train(was_training)

    # --------------------------------------------------------------- training
    def param_groups(
        self, lr: float, encoder_lr_mult: float = 0.1, weight_decay: float = 0.01
    ) -> list[dict[str, Any]]:
        """Four AdamW groups: {encoder, decoder} x {decay, no-decay}.

        v1 applied weight decay to *everything* (biases, LayerNorm, BatchNorm, cls/pos embeddings)
        and used one learning rate for pretrained and random weights.
        """
        groups: dict[tuple[str, bool], list[nn.Parameter]] = {}
        for prefix, module in (("encoder", self.encoder), ("decoder", self.decoder)):
            for name, p in module.named_parameters():
                no_decay = p.ndim <= 1 or name.endswith(".bias") or "pos_embed" in name or "cls_token" in name
                groups.setdefault((prefix, no_decay), []).append(p)
        out = []
        for (prefix, no_decay), params in groups.items():
            mult = encoder_lr_mult if prefix == "encoder" else 1.0
            out.append(
                {
                    "params": params,
                    "lr": lr * mult,
                    "weight_decay": 0.0 if no_decay else weight_decay,
                    "name": f"{prefix}{'_nodecay' if no_decay else ''}",
                }
            )
        return out

    def freeze_encoder(self, frozen: bool = True) -> None:
        self.encoder.set_frozen(frozen)

    def num_parameters(self, trainable_only: bool = False) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad or not trainable_only)

    # ------------------------------------------------------------ checkpoints
    def export_state(self) -> dict[str, Any]:
        """Weights + architecture, loadable with ``torch.load(..., weights_only=True)``."""
        return {
            "format": CHECKPOINT_FORMAT,
            "model_config": config_to_dict(self.config),
            "model": self.state_dict(),
        }

    def save(self, path: str | os.PathLike) -> None:
        torch.save(self.export_state(), path)

    @classmethod
    def from_pretrained(
        cls, ref: str | os.PathLike, map_location: str | torch.device = "cpu", **config_overrides: Any
    ) -> edepth:
        """Load from a file path, a model-zoo name or an ``owner/repo[:file]`` Hugging Face reference."""
        from ..zoo import load_model

        return load_model(ref, map_location=map_location, **config_overrides)

    @classmethod
    def from_checkpoint(
        cls,
        path: str | os.PathLike,
        map_location: str | torch.device = "cpu",
        **config_overrides: Any,
    ) -> edepth:
        """Rebuild the model from a ``save()`` file *or* a trainer checkpoint.

        The encoder is created with ``pretrained=False`` (its weights come from the checkpoint),
        so no network access is needed.  Loading uses ``weights_only=True``: v1's bare
        ``torch.load`` executes arbitrary pickled code from the file.
        """
        ckpt = torch.load(path, map_location=map_location, weights_only=True)
        if not isinstance(ckpt, dict) or "model_config" not in ckpt or "model" not in ckpt:
            raise ValueError(
                f"{path} is not an edepth v2 checkpoint (expected keys 'model_config' and 'model'). "
                "v1 checkpoints are not compatible - see docs/MIGRATION.md."
            )
        cfg = config_from_dict(ModelConfig, ckpt["model_config"])
        cfg = replace(cfg, pretrained=False, **config_overrides)
        model = cls(cfg)
        model.load_state_dict(ckpt["model"])
        return model


def build_model(cfg: ModelConfig) -> edepth:
    return edepth(cfg)


def count_parameters(model: nn.Module) -> dict[str, int]:
    enc = sum(p.numel() for p in getattr(model, "encoder", nn.Module()).parameters())
    total = sum(p.numel() for p in model.parameters())
    return {"total": total, "encoder": enc, "decoder": total - enc}


__all__ = ["edepth", "build_model", "count_parameters", "CHECKPOINT_FORMAT"]
