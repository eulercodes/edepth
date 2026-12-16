"""Inference on images, folders and videos.

``Predictor`` returns a float32 ``(H, W)`` map at the original image resolution:
disparity (larger = closer, arbitrary scale) for ``mode="relative"`` checkpoints and depth in
metres for ``mode="metric"`` ones.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np
import torch

from .data.datasets import read_rgb
from .data.transforms import normalize_image
from .models import edepth
from .temporal import TemporalSmoother
from .viz import colorize, side_by_side

IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff")
VIDEO_SUFFIXES = (".mp4", ".avi", ".mov", ".mkv", ".webm")
KITTI_DEPTH_SCALE = 256.0  # 16-bit PNG: value = metres * 256 (same as the KITTI benchmark)


def resolve_device(device: str = "auto") -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


class Predictor:
    def __init__(
        self,
        model: edepth | str | Path,
        device: str = "auto",
        input_size: int | None = 518,
        flip_tta: bool = False,
        fp16: bool = False,
    ) -> None:
        self.device = resolve_device(device)
        if not isinstance(model, edepth):
            model = edepth.from_pretrained(model, map_location="cpu")
        self.model = model.to(self.device).eval()
        self.input_size, self.flip_tta = input_size, flip_tta
        self.fp16 = fp16 and self.device.type == "cuda"

    @property
    def mode(self) -> str:
        return self.model.config.mode

    @torch.no_grad()
    def predict(self, image: str | Path | np.ndarray) -> np.ndarray:
        """``image``: path or ``(H, W, 3)`` uint8 **RGB** array."""
        rgb = read_rgb(image) if isinstance(image, (str, Path)) else image
        if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
            raise ValueError("image must be an (H, W, 3) uint8 RGB array")
        x = normalize_image(rgb)[None].to(self.device)
        with torch.autocast(self.device.type, dtype=torch.float16, enabled=self.fp16):
            out = self.model.predict(x, input_size=self.input_size, flip_tta=self.flip_tta)
        return out[0, 0].float().cpu().numpy()


def save_outputs(
    pred: np.ndarray,
    image_rgb: np.ndarray,
    stem: Path,
    mode: str,
    cmap: str = "turbo",
    save_npy: bool = True,
    save_png16: bool = False,
    save_color: bool = True,
    save_comparison: bool = False,
) -> dict[str, Path]:
    """Write ``<stem>.npy`` / ``_16bit.png`` / ``_depth.png`` / ``_comparison.png``.

    The 16-bit PNG means different things per mode: *metric* stores ``metres * 256`` (clipped to
    16 bit, KITTI convention); *relative* stores disparity min-max normalised to 0..65535, i.e.
    it has **no physical unit**.
    """
    stem.parent.mkdir(parents=True, exist_ok=True)
    written: dict[str, Path] = {}
    if save_npy:
        written["npy"] = stem.with_name(stem.name + ".npy")
        np.save(written["npy"], pred.astype(np.float32))
    if save_png16:
        if mode == "metric":
            arr = np.clip(pred * KITTI_DEPTH_SCALE, 0, 65535)
        else:
            lo, hi = float(pred.min()), float(pred.max())
            arr = (pred - lo) / max(hi - lo, 1e-8) * 65535.0
        written["png16"] = stem.with_name(stem.name + "_16bit.png")
        cv2.imwrite(str(written["png16"]), arr.astype(np.uint16))
    if save_color or save_comparison:
        # near = warm for both modes: disparity is already "closer = larger"; metric depth is inverted
        shown = -pred if mode == "metric" else pred
        color = colorize(shown, cmap=cmap)
        if save_color:
            written["color"] = stem.with_name(stem.name + "_depth.png")
            cv2.imwrite(str(written["color"]), cv2.cvtColor(color, cv2.COLOR_RGB2BGR))
        if save_comparison:
            written["comparison"] = stem.with_name(stem.name + "_comparison.png")
            cv2.imwrite(
                str(written["comparison"]), cv2.cvtColor(side_by_side(image_rgb, color), cv2.COLOR_RGB2BGR)
            )
    return written


def iter_images(path: Path) -> Iterator[Path]:
    if path.is_file():
        yield path
        return
    for p in sorted(path.rglob("*")):
        if p.suffix.lower() in IMAGE_SUFFIXES:
            yield p


def predict_path(
    predictor: Predictor,
    source: str | Path,
    out_dir: str | Path,
    smooth: float = 0.0,
    **save_kwargs,
) -> list[Path]:
    """Run on an image, a folder of images or a video; returns the main output files.

    ``smooth`` (video only) is the temporal-smoothing weight, see :func:`predict_video`.
    """
    source, out_dir = Path(source), Path(out_dir)
    if source.suffix.lower() in VIDEO_SUFFIXES:
        return [
            predict_video(
                predictor,
                source,
                out_dir / f"{source.stem}_depth.mp4",
                cmap=save_kwargs.get("cmap", "turbo"),
                smooth=smooth,
            )
        ]
    if not source.exists():
        raise FileNotFoundError(source)
    outputs: list[Path] = []
    for img_path in iter_images(source):
        rgb = read_rgb(img_path)
        pred = predictor.predict(rgb)
        rel = img_path.relative_to(source) if source.is_dir() else Path(img_path.name)
        written = save_outputs(pred, rgb, out_dir / rel.with_suffix(""), predictor.mode, **save_kwargs)
        outputs.extend(written.values())
    if not outputs:
        raise FileNotFoundError(f"no images found in {source}")
    return outputs


def predict_video(
    predictor: Predictor, src: Path, dst: Path, cmap: str = "turbo", smooth: float = 0.0
) -> Path:
    """Per-frame prediction, optionally smoothed over time.

    There is no temporal model: with ``smooth=0`` expect flicker in relative mode because scale and
    shift are re-estimated for every frame.  ``smooth`` in ``(0, 1)`` is the weight of the previous
    frame in :class:`~edepth.temporal.TemporalSmoother` (0.8 is a good start).  Colours are mapped
    with a per-frame range, so also pass ``smooth`` for metric models if the colours pulse.
    """
    smoother = TemporalSmoother(predictor.mode, smooth) if smooth > 0 else None
    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        raise FileNotFoundError(f"cannot open video {src}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    dst.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(dst), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w * 2, h))  # type: ignore[attr-defined]
    try:
        while True:
            ok, frame_bgr = cap.read()
            if not ok:
                break
            rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            pred = predictor.predict(rgb)
            if smoother is not None:
                pred = smoother.update(pred, rgb)
            shown = -pred if predictor.mode == "metric" else pred
            both = side_by_side(rgb, colorize(shown, cmap=cmap))
            writer.write(cv2.cvtColor(both, cv2.COLOR_RGB2BGR))
    finally:
        cap.release()
        writer.release()
    return dst
