"""edepth - monocular depth estimation with a DINOv2 encoder and a DPT decoder."""

from ._version import __version__
from .config import (
    MODEL_PRESETS,
    ConfigError,
    DataConfig,
    ExperimentConfig,
    LossConfig,
    ModelConfig,
    OptimConfig,
    TrainConfig,
    load_config,
)
from .models import EDepth

__all__ = [
    "MODEL_PRESETS",
    "ConfigError",
    "DataConfig",
    "EDepth",
    "ExperimentConfig",
    "LossConfig",
    "ModelConfig",
    "OptimConfig",
    "TrainConfig",
    "__version__",
    "load_config",
]
