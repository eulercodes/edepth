"""ONNX export with a numerical parity check.

v1's 430-line exporter advertised TensorRT, OpenVINO, CoreML and quantisation but never verified
that an exported model reproduced the PyTorch output.  Here: one format (ONNX), and the export
fails loudly if ONNX Runtime disagrees with PyTorch beyond a tolerance.  TensorRT / OpenVINO /
CoreML conversion starts from the ONNX file with those vendors' own tools.
"""

from __future__ import annotations

import contextlib
import functools
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .models import edepth
from .quantize import PRECISIONS, compare_outputs, to_fp16, to_int8_dynamic, to_int8_static


@contextlib.contextmanager
def _onnx_friendly_pos_embed():
    """ONNX has no anti-aliased bicubic resize, which timm uses to resample position embeddings.

    Anti-aliasing only matters when the grid is *shrunk*; we disable it for both the export and
    the PyTorch reference used by the parity check, so the comparison stays like-for-like.
    """
    import timm.models.vision_transformer as vit

    original = vit.resample_abs_pos_embed
    vit.resample_abs_pos_embed = functools.partial(original, antialias=False)
    try:
        yield
    finally:
        vit.resample_abs_pos_embed = original


class _Wrapper(nn.Module):
    def __init__(self, model: edepth) -> None:
        super().__init__()
        self.model = model

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        return self.model(image)


def export_onnx(
    model: edepth,
    path: str | Path,
    height: int = 518,
    width: int = 518,
    opset: int = 18,
    dynamic_batch: bool = True,
    verify: bool = True,
    atol: float = 1e-3,
    precision: str = "fp32",
    calibration_dir: str | Path | None = None,
    calibration_samples: int = 32,
    min_correlation: float = 0.98,
    max_rel_err: float = 0.05,
) -> dict[str, float]:
    """Export ``model`` for a **fixed** ``height x width`` (multiples of the patch size).

    Spatial dimensions are static because the ViT position-embedding interpolation is traced for
    one grid; export one file per resolution you need.

    ``precision``: ``fp32`` (default, must match PyTorch within ``atol``), ``fp16``,
    ``int8-dynamic`` (weight-only, no data needed) or ``int8-static`` (needs ``calibration_dir``).
    Converted files are checked against the PyTorch output: they must reach ``min_correlation``
    and stay under ``max_rel_err`` (mean relative error); the correlation test is skipped when the
    reference output is nearly constant. The ``atol`` check applies to fp32 only.
    Returns the comparison metrics and the file sizes in MB.
    """
    if precision not in PRECISIONS:
        raise ValueError(f"precision must be one of {PRECISIONS}, got {precision!r}")
    if precision == "int8-static" and calibration_dir is None:
        raise ValueError("precision='int8-static' needs calibration_dir (a folder of representative images)")
    p = model.patch_size
    if height % p or width % p:
        raise ValueError(f"height/width must be multiples of the patch size ({p})")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    model = model.eval().cpu()
    dummy = torch.randn(1, 3, height, width)
    dynamic_axes = {"image": {0: "batch"}, "depth": {0: "batch"}} if dynamic_batch else None
    fp32_path = path if precision == "fp32" else path.with_name(path.stem + ".fp32.tmp.onnx")
    with torch.no_grad(), _onnx_friendly_pos_embed():
        torch.onnx.export(
            _Wrapper(model),
            (dummy,),
            str(fp32_path),
            input_names=["image"],
            output_names=["depth"],
            opset_version=opset,
            dynamic_axes=dynamic_axes,
            dynamo=False,
        )
    result: dict[str, float] = {}
    if precision != "fp32":
        try:
            if precision == "fp16":
                to_fp16(fp32_path, path)
            elif precision == "int8-dynamic":
                to_int8_dynamic(fp32_path, path)
            else:
                to_int8_static(fp32_path, path, Path(calibration_dir), height, width, calibration_samples)  # type: ignore[arg-type]
            result["fp32_size_mb"] = fp32_path.stat().st_size / 2**20
        finally:
            fp32_path.unlink(missing_ok=True)
    result["size_mb"] = path.stat().st_size / 2**20
    if verify:
        import onnxruntime as ort

        sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        with torch.no_grad(), _onnx_friendly_pos_embed():
            ref = model(dummy).numpy()
        got = sess.run(None, {"image": dummy.numpy()})[0]
        metrics = compare_outputs(ref, got)
        result.update(metrics)
        diff = metrics["max_abs_diff"]
        if precision == "fp32":
            if not np.isfinite(diff) or diff > atol:
                raise RuntimeError(
                    f"ONNX output differs from PyTorch by {diff:.3e} (> atol={atol:g}); "
                    "the exported file should not be used"
                )
        elif (
            not np.isfinite(diff)
            or metrics["mean_rel_err"] > max_rel_err
            or (metrics["spread"] > 0.05 and metrics["correlation"] < min_correlation)
        ):
            raise RuntimeError(
                f"{precision} output is too far from PyTorch (mean relative error {metrics['mean_rel_err']:.4f} "
                f"> {max_rel_err}, or correlation {metrics['correlation']:.4f} < {min_correlation}); "
                "the exported file should not be used"
            )
    return result
