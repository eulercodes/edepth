"""Post-training conversion of an exported fp32 ONNX file: fp16 and int8.

All three conversions are *post-training* and use onnxruntime's own tools, so they need no
training data beyond an optional calibration folder.  Whether the accuracy loss is acceptable for
a given trained model must be checked on that model: ``edepth eval`` accuracy is not measured
here, only closeness to the fp32 output (see :func:`compare_outputs`).
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import numpy as np

PRECISIONS = ("fp32", "fp16", "int8-dynamic", "int8-static")
_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def to_fp16(src: Path, dst: Path) -> None:
    """Weights and ops in float16; the model's input and output stay float32 (``keep_io_types``)."""
    import onnx
    from onnxruntime.transformers.float16 import convert_float_to_float16

    model = onnx.load(str(src))
    converted = convert_float_to_float16(model, keep_io_types=True)
    onnx.save(converted, str(dst))


def to_int8_dynamic(src: Path, dst: Path) -> None:
    """Weight-only int8 for MatMul / Gemm (the ViT's linear layers); activations quantised at run time.

    Needs no calibration data.  Convolutions (the decoder) stay float32.
    """
    from onnxruntime.quantization import QuantType, quantize_dynamic

    quantize_dynamic(
        str(src),
        str(dst),
        weight_type=QuantType.QInt8,
        op_types_to_quantize=["MatMul", "Gemm"],
    )


class FolderCalibration:
    """Feeds ``samples`` images from ``folder`` (resized to ``height x width``) to the calibrator."""

    def __init__(self, folder: Path, height: int, width: int, samples: int = 32, input_name: str = "image"):
        import cv2

        from .data.datasets import read_rgb
        from .data.transforms import normalize_image

        paths = sorted(p for p in Path(folder).rglob("*") if p.suffix.lower() in _IMAGE_SUFFIXES)
        if not paths:
            raise FileNotFoundError(f"no images found in calibration folder {folder}")
        self._batches: Iterator[dict[str, np.ndarray]] = iter(
            [
                {
                    input_name: normalize_image(
                        cv2.resize(read_rgb(p), (width, height), interpolation=cv2.INTER_AREA)
                    )
                    .numpy()[None]
                    .astype(np.float32)
                }
                for p in paths[:samples]
            ]
        )

    def get_next(self) -> dict[str, np.ndarray] | None:
        return next(self._batches, None)


def to_int8_static(
    src: Path, dst: Path, calibration_dir: Path, height: int, width: int, samples: int = 32
) -> None:
    """Full int8 (weights and activations, QDQ format) calibrated on real images.

    Use ~32-128 images that look like your deployment data.  Calibrating on unrepresentative
    images is the usual reason for a bad int8 model.
    """
    from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static

    inner = FolderCalibration(calibration_dir, height, width, samples)

    class _Reader(CalibrationDataReader):
        def get_next(self):
            return inner.get_next()

    quantize_static(
        str(src),
        str(dst),
        _Reader(),
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
    )


def compare_outputs(ref: np.ndarray, got: np.ndarray) -> dict[str, float]:
    """How close a converted model's output is to the reference (all scale-aware except the first)."""
    ref64, got64 = ref.astype(np.float64).ravel(), got.astype(np.float64).ravel()
    diff = np.abs(ref64 - got64)
    corr = float(np.corrcoef(ref64, got64)[0, 1]) if ref64.std() > 0 and got64.std() > 0 else 0.0
    return {
        "max_abs_diff": float(diff.max()),
        "mean_rel_err": float(diff.mean() / max(np.abs(ref64).mean(), 1e-12)),
        "correlation": corr,
        # how much the reference output varies relative to its level; correlation is only
        # meaningful when this is not ~0 (a nearly constant map has pure-noise correlation)
        "spread": float(ref64.std() / max(np.abs(ref64).mean(), 1e-12)),
    }
