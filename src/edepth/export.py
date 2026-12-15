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
) -> dict[str, float]:
    """Export ``model`` for a **fixed** ``height x width`` (multiples of the patch size).

    Spatial dimensions are static because the ViT position-embedding interpolation is traced for
    one grid; export one file per resolution you need.  Returns ``{"max_abs_diff": ...}``.
    """
    p = model.patch_size
    if height % p or width % p:
        raise ValueError(f"height/width must be multiples of the patch size ({p})")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    model = model.eval().cpu()
    dummy = torch.randn(1, 3, height, width)
    dynamic_axes = {"image": {0: "batch"}, "depth": {0: "batch"}} if dynamic_batch else None
    with torch.no_grad(), _onnx_friendly_pos_embed():
        torch.onnx.export(
            _Wrapper(model),
            (dummy,),
            str(path),
            input_names=["image"],
            output_names=["depth"],
            opset_version=opset,
            dynamic_axes=dynamic_axes,
            dynamo=False,
        )
    result: dict[str, float] = {}
    if verify:
        import onnxruntime as ort

        sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        with torch.no_grad(), _onnx_friendly_pos_embed():
            ref = model(dummy).numpy()
        got = sess.run(None, {"image": dummy.numpy()})[0]
        diff = float(np.abs(ref - got).max())
        result["max_abs_diff"] = diff
        if not np.isfinite(diff) or diff > atol:
            raise RuntimeError(
                f"ONNX output differs from PyTorch by {diff:.3e} (> atol={atol:g}); "
                "the exported file should not be used"
            )
    return result
