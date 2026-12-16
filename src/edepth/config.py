"""Typed experiment configuration: plain dataclasses + YAML, nothing else.

Design notes
------------
* One small, strict schema.  Unknown keys raise an error (with a hint) instead
  of being silently ignored.
* ``key=value`` command-line overrides (``train.epochs=5``) are applied to the
  raw mapping before validation, so they go through the same checks as YAML.
* No global state and no import-time side effects.
"""

from __future__ import annotations

import dataclasses
import difflib
import types
import typing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TypeVar, Union, cast

import yaml

T = TypeVar("T")

MODES = ("relative", "metric")
READOUTS = ("project", "add", "ignore")
DEPTH_PARAMS = ("log", "linear")
PRECISIONS = ("fp32", "bf16", "fp16")


class ConfigError(ValueError):
    """Raised for invalid or unknown configuration values."""


# --------------------------------------------------------------------------- #
# Model
# --------------------------------------------------------------------------- #
@dataclass
class ModelConfig:
    """Architecture of :class:`edepth.models.edepth`.

    ``mode="relative"`` predicts affine-invariant *disparity* (inverse depth up
    to an unknown scale and shift, MiDaS / DPT / Depth-Anything convention).
    ``mode="metric"`` predicts depth in metres inside ``[min_depth, max_depth]``.
    """

    encoder: str = "vit_small_patch14_dinov2"
    pretrained: bool = True
    out_indices: tuple[int, ...] | None = None  # 4 block indices; None -> evenly spaced
    features: int = 64  # width of the fusion path
    out_channels: tuple[int, ...] = (48, 96, 192, 384)  # width of each reassembled level
    readout: str = "project"  # how the [CLS] token is merged (DPT: project|add|ignore)
    use_bn: bool = False  # BatchNorm in fusion blocks (DPT disables it for depth)
    mode: str = "relative"
    min_depth: float = 0.1  # metric mode: lower bound of the output range [m]
    max_depth: float = 80.0  # metric mode: upper bound of the output range [m]
    depth_param: str = "log"  # metric mode: "log" (log-uniform bins) or "linear"
    drop_path_rate: float = 0.0

    def __post_init__(self) -> None:
        if self.mode not in MODES:
            raise ConfigError(f"model.mode must be one of {MODES}, got {self.mode!r}")
        if self.readout not in READOUTS:
            raise ConfigError(f"model.readout must be one of {READOUTS}, got {self.readout!r}")
        if self.depth_param not in DEPTH_PARAMS:
            raise ConfigError(f"model.depth_param must be one of {DEPTH_PARAMS}")
        if len(self.out_channels) != 4:
            raise ConfigError("model.out_channels needs exactly 4 entries (one per level)")
        if self.out_indices is not None and len(self.out_indices) != 4:
            raise ConfigError("model.out_indices needs exactly 4 entries")
        if self.features < 2 or self.features % 2:
            raise ConfigError("model.features must be an even integer >= 2")
        if not 0 < self.min_depth < self.max_depth:
            raise ConfigError("need 0 < model.min_depth < model.max_depth")
        if not 0.0 <= self.drop_path_rate < 1.0:
            raise ConfigError("model.drop_path_rate must be in [0, 1)")


#: Head widths are sized after the public Depth-Anything-V2 S/B/L variants.
MODEL_PRESETS: dict[str, dict[str, Any]] = {
    "s": dict(encoder="vit_small_patch14_dinov2", features=64, out_channels=(48, 96, 192, 384)),
    "b": dict(encoder="vit_base_patch14_dinov2", features=128, out_channels=(96, 192, 384, 768)),
    "l": dict(encoder="vit_large_patch14_dinov2", features=256, out_channels=(256, 512, 1024, 1024)),
}


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
@dataclass
class DataConfig:
    """Dataset layout and augmentation.

    ``name="folder"``   -> ``<root>/<split>/rgb/*.{jpg,png}`` + ``<root>/<split>/depth/<stem>.png``
    ``name="filelist"`` -> text files with ``rgb_path depth_path`` per line (relative to ``root``)
    """

    name: str = "folder"
    root: str = "data/nyu"
    train_split: str = "train"
    val_split: str = "val"
    train_list: str | None = None
    val_list: str | None = None
    depth_scale: float = 1000.0  # stored integer value / depth_scale = metres
    min_depth: float = 1e-3  # valid-pixel range (training mask *and* evaluation)
    max_depth: float = 10.0
    train_size: tuple[int, int] = (392, 518)  # (H, W) crop; keep multiples of the patch size
    # Random rescale before cropping.  Keep (1, 1) for *metric* training: rescaling an image
    # changes its apparent focal length, which makes metric depth ambiguous.
    random_scale: tuple[float, float] = (1.0, 1.0)
    hflip: bool = True
    color_jitter: bool = True
    eval_crop: str | None = None  # "eigen" (NYU), "garg" (KITTI) or None
    batch_size: int = 8
    val_batch_size: int = 1
    num_workers: int = 4

    def __post_init__(self) -> None:
        if self.name not in ("folder", "filelist"):
            raise ConfigError("data.name must be 'folder' or 'filelist'")
        if self.name == "filelist" and not (self.train_list or self.val_list):
            raise ConfigError("data.name='filelist' needs data.train_list and/or data.val_list")
        if self.depth_scale <= 0:
            raise ConfigError("data.depth_scale must be > 0")
        if not 0 <= self.min_depth < self.max_depth:
            raise ConfigError("need 0 <= data.min_depth < data.max_depth")
        if self.eval_crop not in (None, "eigen", "garg"):
            raise ConfigError("data.eval_crop must be null, 'eigen' or 'garg'")
        lo, hi = self.random_scale
        if not 0 < lo <= hi:
            raise ConfigError("data.random_scale must satisfy 0 < lo <= hi")


# --------------------------------------------------------------------------- #
# Loss / optimisation / training loop
# --------------------------------------------------------------------------- #
@dataclass
class LossConfig:
    """``terms`` maps loss name -> weight.  Available: ssi, gm, silog, berhu."""

    terms: dict[str, float] = field(default_factory=lambda: {"ssi": 1.0, "gm": 2.0})
    silog_lambda: float = 0.85
    silog_alpha: float = 10.0
    ssi_trim: float = 0.0  # fraction of highest-error pixels ignored (MiDaS uses 0.2)
    gm_scales: int = 4

    def __post_init__(self) -> None:
        known = {"ssi", "gm", "silog", "berhu"}
        bad = set(self.terms) - known
        if bad:
            raise ConfigError(f"unknown loss term(s) {sorted(bad)}; available: {sorted(known)}")
        if not self.terms or any(w < 0 for w in self.terms.values()):
            raise ConfigError("loss.terms needs at least one term and non-negative weights")
        if not 0.0 <= self.silog_lambda <= 1.0:
            raise ConfigError("loss.silog_lambda must be in [0, 1]")
        if not 0.0 <= self.ssi_trim < 1.0:
            raise ConfigError("loss.ssi_trim must be in [0, 1)")


@dataclass
class OptimConfig:
    lr: float = 5e-5  # decoder / head learning rate
    encoder_lr_mult: float = 0.1  # encoder lr = lr * mult (pretrained weights: gentler)
    weight_decay: float = 0.01  # applied to weight matrices only, never to biases / norms
    betas: tuple[float, float] = (0.9, 0.999)
    warmup_steps: int = 500
    schedule: str = "cosine"  # "cosine" | "poly"
    min_lr_ratio: float = 0.01
    grad_clip: float = 1.0  # 0 disables
    accum_steps: int = 1

    def __post_init__(self) -> None:
        if self.schedule not in ("cosine", "poly"):
            raise ConfigError("optim.schedule must be 'cosine' or 'poly'")
        if self.lr <= 0 or self.encoder_lr_mult < 0:
            raise ConfigError("optim.lr must be > 0 and optim.encoder_lr_mult >= 0")
        if self.accum_steps < 1:
            raise ConfigError("optim.accum_steps must be >= 1")


@dataclass
class TrainConfig:
    epochs: int = 20
    precision: str = "bf16"  # fp32 | bf16 | fp16 (fp16 uses a GradScaler; CUDA only)
    seed: int = 0
    out_dir: str = "runs/edepth"
    val_every: int = 1
    save_every: int = 1
    keep_last: int = 3
    monitor: str = "abs_rel"  # validation metric that decides ``best.pt``
    monitor_mode: str = "min"  # "min" | "max"
    log_every: int = 50
    freeze_encoder_epochs: int = 0  # warm up the fresh decoder before touching the encoder
    ddp_find_unused: bool = False
    resume: str | None = None  # path to a checkpoint, or "auto" for <out_dir>/last.pt

    def __post_init__(self) -> None:
        if self.precision not in PRECISIONS:
            raise ConfigError(f"train.precision must be one of {PRECISIONS}")
        if self.monitor_mode not in ("min", "max"):
            raise ConfigError("train.monitor_mode must be 'min' or 'max'")
        if self.epochs < 1 or self.keep_last < 0:
            raise ConfigError("train.epochs must be >= 1 and train.keep_last >= 0")


@dataclass
class ExperimentConfig:
    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    optim: OptimConfig = field(default_factory=OptimConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    def __post_init__(self) -> None:
        # The loss family has to match what the network predicts.
        relative_only = {"ssi", "gm"}
        metric_only = {"silog", "berhu"}
        terms = set(self.loss.terms)
        if self.model.mode == "relative" and terms & metric_only:
            raise ConfigError(
                f"model.mode='relative' predicts affine-invariant disparity; loss terms "
                f"{sorted(terms & metric_only)} compare absolute values. Use ssi/gm."
            )
        if self.model.mode == "metric" and terms & relative_only and not terms & metric_only:
            raise ConfigError(
                "model.mode='metric' needs at least one absolute loss (silog or berhu) so the "
                "scale is actually supervised."
            )


# --------------------------------------------------------------------------- #
# (De)serialisation
# --------------------------------------------------------------------------- #
def _coerce(tp: Any, value: Any, path: str) -> Any:
    origin = typing.get_origin(tp)
    if dataclasses.is_dataclass(tp):
        if not isinstance(value, dict):
            raise ConfigError(f"{path}: expected a mapping, got {type(value).__name__}")
        return config_from_dict(cast("type[Any]", tp), value, path + ".")
    if origin is Union or origin is types.UnionType:
        args = [a for a in typing.get_args(tp) if a is not type(None)]
        return None if value is None else _coerce(args[0], value, path)
    if origin is tuple:
        if not isinstance(value, (list, tuple)):
            raise ConfigError(f"{path}: expected a list, got {type(value).__name__}")
        targs = typing.get_args(tp)
        if len(targs) == 2 and targs[1] is Ellipsis:
            return tuple(_coerce(targs[0], v, path) for v in value)
        if len(targs) != len(value):
            raise ConfigError(f"{path}: expected {len(targs)} values, got {len(value)}")
        return tuple(_coerce(a, v, path) for a, v in zip(targs, value))
    if origin is dict:
        if not isinstance(value, dict):
            raise ConfigError(f"{path}: expected a mapping")
        return dict(value)
    try:
        if tp is float:
            return float(value)  # also parses YAML's "5e-5" (PyYAML reads it as a string)
        if tp is int:
            if isinstance(value, bool) or int(value) != float(value):
                raise ValueError
            return int(value)
        if tp is bool:
            if not isinstance(value, bool):
                raise ValueError
            return value
        if tp is str:
            return str(value)
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"{path}: cannot interpret {value!r} as {tp.__name__}") from exc
    return value


def config_from_dict(cls: type[T], data: dict[str, Any], path: str = "") -> T:
    """Build dataclass ``cls`` from a mapping, rejecting unknown keys."""
    hints = typing.get_type_hints(cls)
    known = {f.name for f in dataclasses.fields(cls) if f.init}  # type: ignore[arg-type]
    for key in data:
        if key not in known:
            guess = difflib.get_close_matches(key, sorted(known), n=1)
            hint = f" (did you mean {guess[0]!r}?)" if guess else ""
            raise ConfigError(f"unknown config key '{path + key}'{hint}")
    kwargs = {k: _coerce(hints[k], v, f"{path}{k}") for k, v in data.items()}
    try:
        return cls(**kwargs)
    except ConfigError as exc:
        raise ConfigError(str(exc)) from None


def config_to_dict(cfg: Any) -> dict[str, Any]:
    """Plain, YAML/``torch.load(weights_only=True)``-friendly dict (tuples stay tuples)."""
    return dataclasses.asdict(cfg)


def apply_overrides(raw: dict[str, Any], overrides: list[str]) -> dict[str, Any]:
    """Apply ``dotted.key=value`` overrides to a nested mapping (values parsed as YAML)."""
    for item in overrides:
        if "=" not in item:
            raise ConfigError(f"override {item!r} must look like section.key=value")
        key, _, text = item.partition("=")
        node = raw
        *parents, leaf = key.strip().split(".")
        for part in parents:
            node = node.setdefault(part, {})
            if not isinstance(node, dict):
                raise ConfigError(f"override {item!r}: '{part}' is not a section")
        node[leaf] = yaml.safe_load(text)
    return raw


def load_config(path: str | Path | None, overrides: list[str] | None = None) -> ExperimentConfig:
    raw: dict[str, Any] = {}
    if path is not None:
        with open(path, encoding="utf-8") as fh:
            raw = yaml.safe_load(fh) or {}
        if not isinstance(raw, dict):
            raise ConfigError(f"{path}: top level must be a mapping")
    apply_overrides(raw, overrides or [])
    return config_from_dict(ExperimentConfig, raw)


def save_config(cfg: ExperimentConfig, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        yaml.safe_dump(_plain(config_to_dict(cfg)), fh, sort_keys=False)


def _plain(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_plain(v) for v in obj]
    return obj
