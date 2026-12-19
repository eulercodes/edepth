"""``edepth`` command line interface."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from ._version import __version__


def _setup_logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="edepth", description="Monocular depth estimation with a DINOv2 + DPT model."
    )
    p.add_argument("--version", action="version", version=f"edepth {__version__}")
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="command", required=True)

    t = sub.add_parser("train", help="train from a YAML config")
    t.add_argument("--config", "-c", required=True)
    t.add_argument("overrides", nargs="*", help="section.key=value overrides, e.g. train.epochs=5")

    e = sub.add_parser("eval", help="evaluate a checkpoint on the validation split")
    e.add_argument("--config", "-c", required=True, help="YAML with a `data` section")
    e.add_argument("--checkpoint", required=True)
    e.add_argument("--device", default="auto")
    e.add_argument("--input-size", type=int, default=None, help="shorter-side resize before the forward pass")
    e.add_argument("--max-batches", type=int, default=None)
    e.add_argument("overrides", nargs="*")

    r = sub.add_parser("predict", help="depth for an image, a folder of images or a video")
    r.add_argument("--checkpoint", required=True)
    r.add_argument("--input", "-i", required=True)
    r.add_argument("--output", "-o", default="outputs")
    r.add_argument("--device", default="auto")
    r.add_argument("--input-size", type=int, default=518)
    r.add_argument("--flip-tta", action="store_true", help="average with the h-flipped prediction")
    r.add_argument("--fp16", action="store_true")
    r.add_argument("--cmap", default="turbo")
    r.add_argument("--no-color", action="store_true")
    r.add_argument("--no-npy", action="store_true")
    r.add_argument("--png16", action="store_true", help="also write a 16-bit PNG")
    r.add_argument("--comparison", action="store_true", help="also write RGB | depth side by side")
    r.add_argument(
        "--smooth",
        type=float,
        default=0.0,
        help="video only: temporal smoothing weight in [0, 1), e.g. 0.8 (0 = off)",
    )

    x = sub.add_parser("export", help="export a checkpoint to ONNX (with a parity check)")
    x.add_argument("--checkpoint", required=True)
    x.add_argument("--output", "-o", required=True)
    x.add_argument("--size", type=int, nargs=2, metavar=("H", "W"), default=[518, 518])
    x.add_argument("--opset", type=int, default=18)
    x.add_argument("--static-batch", action="store_true")
    x.add_argument("--no-verify", action="store_true")
    x.add_argument(
        "--precision",
        choices=["fp32", "fp16", "int8-dynamic", "int8-static"],
        default="fp32",
        help="post-training conversion of the exported file (default: fp32)",
    )
    x.add_argument("--calibration-dir", type=Path, help="folder of images, required for int8-static")
    x.add_argument("--calibration-samples", type=int, default=32)

    b = sub.add_parser("benchmark", help="measure latency / throughput")
    src = b.add_mutually_exclusive_group()
    src.add_argument("--checkpoint")
    src.add_argument("--preset", default="s", help="random-weight preset: s | b | l")
    b.add_argument("--size", type=int, nargs=2, metavar=("H", "W"), default=[518, 518])
    b.add_argument("--batch-size", type=int, default=1)
    b.add_argument("--device", default="cpu")
    b.add_argument("--iters", type=int, default=10)
    b.add_argument("--fp16", action="store_true")
    b.add_argument(
        "--grid",
        action="store_true",
        help="benchmark every preset at several input sizes and print a Markdown table",
    )
    b.add_argument("--presets", nargs="+", default=["s", "b", "l"], help="with --grid")
    b.add_argument("--sizes", type=int, nargs="+", default=[224, 308, 518], help="with --grid (square sizes)")
    b.add_argument("--markdown", type=Path, help="with --grid: also write the table to this file")

    for name, text in (
        ("pointcloud", "depth -> 3D point cloud (.ply, with colours)"),
        ("normals", "depth -> surface-normal map (.png) and optional .npy"),
    ):
        g = sub.add_parser(name, help=text)
        g.add_argument("--input", "-i", required=True, help="RGB image")
        g.add_argument("--output", "-o", required=True, type=Path)
        src_g = g.add_mutually_exclusive_group(required=True)
        src_g.add_argument("--checkpoint", help="model reference (file, zoo name or owner/repo)")
        src_g.add_argument(
            "--depth", type=Path, help="existing depth in metres as .npy, same size as the image"
        )
        g.add_argument("--device", default="auto")
        g.add_argument("--input-size", type=int, default=518)
        g.add_argument(
            "--hfov", type=float, default=60.0, help="horizontal field of view in degrees (default 60)"
        )
        g.add_argument("--fx", type=float, help="focal length in pixels; overrides --hfov")
        g.add_argument("--fy", type=float, help="vertical focal length in pixels (default: --fx)")
        g.add_argument(
            "--relative-ok",
            action="store_true",
            help="allow a relative (disparity) model: output uses a distorted, unitless pseudo-depth",
        )
        if name == "pointcloud":
            g.add_argument("--stride", type=int, default=2, help="keep every N-th pixel (default 2)")
            g.add_argument("--max-depth", type=float, help="drop points farther than this")
        else:
            g.add_argument("--save-npy", action="store_true", help="also write the (H, W, 3) normals as .npy")

    h = sub.add_parser(
        "hub-prepare", help="package a checkpoint (weights, config, model card) for the Hugging Face Hub"
    )
    h.add_argument("--checkpoint", required=True)
    h.add_argument("--output", "-o", required=True, type=Path)
    h.add_argument("--name", required=True, help="e.g. edepth-s-metric-indoor")
    h.add_argument("--dataset", default="not specified")
    h.add_argument(
        "--metrics", type=Path, help="JSON file written from `edepth eval` output; omit if not evaluated"
    )
    h.add_argument("--repo", help="Hub id used in the usage snippet, e.g. eulercodes/edepth-s")

    sub.add_parser("info", help="print the available model presets and published models")
    return p


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    _setup_logging(args.verbose)

    if args.command == "train":
        from .config import load_config
        from .train import train

        cfg = load_config(args.config, args.overrides)
        result = train(cfg)
        print(json.dumps({k: v for k, v in result.items() if k != "history"}, indent=2, default=str))

    elif args.command == "eval":
        from torch.utils.data import DataLoader

        from .config import load_config
        from .data import build_dataset
        from .evaluate import evaluate
        from .models import edepth
        from .predict import resolve_device

        cfg = load_config(args.config, args.overrides)
        device = resolve_device(args.device)
        model = edepth.from_pretrained(args.checkpoint).to(device)
        loader = DataLoader(
            build_dataset(cfg.data, "val"),
            batch_size=cfg.data.val_batch_size,
            num_workers=cfg.data.num_workers,
        )
        metrics = evaluate(
            model,
            loader,
            model.config,
            cfg.data,
            device,
            precision="fp32",
            max_batches=args.max_batches,
            input_size=args.input_size,
        )
        print(json.dumps(metrics, indent=2))

    elif args.command == "predict":
        from .predict import Predictor, predict_path

        predictor = Predictor(args.checkpoint, args.device, args.input_size, args.flip_tta, args.fp16)
        files = predict_path(
            predictor,
            args.input,
            args.output,
            cmap=args.cmap,
            save_npy=not args.no_npy,
            save_png16=args.png16,
            save_color=not args.no_color,
            save_comparison=args.comparison,
            smooth=args.smooth,
        )
        print(f"wrote {len(files)} file(s) to {args.output}")

    elif args.command == "export":
        from .export import export_onnx
        from .models import edepth

        model = edepth.from_pretrained(args.checkpoint)
        height, width = args.size
        res = export_onnx(
            model,
            args.output,
            height,
            width,
            opset=args.opset,
            dynamic_batch=not args.static_batch,
            verify=not args.no_verify,
            precision=args.precision,
            calibration_dir=args.calibration_dir,
            calibration_samples=args.calibration_samples,
        )
        print(f"exported {args.output}  {json.dumps(res)}")

    elif args.command == "benchmark":
        from .bench import benchmark, benchmark_grid, grid_to_markdown, hardware_description
        from .models import edepth

        if args.grid:
            rows = benchmark_grid(args.presets, args.sizes, device=args.device, iters=args.iters)
            table = grid_to_markdown(rows, hardware_description())
            print(table)
            if args.markdown:
                args.markdown.write_text(table, encoding="utf-8")
            return 0

        model = (
            edepth.from_pretrained(args.checkpoint)
            if args.checkpoint
            else edepth.from_preset(args.preset, pretrained=False)
        )
        print(
            json.dumps(
                benchmark(
                    model,
                    args.size[0],
                    args.size[1],
                    batch_size=args.batch_size,
                    device=args.device,
                    iters=args.iters,
                    fp16=args.fp16,
                ),
                indent=2,
            )
        )

    elif args.command in ("pointcloud", "normals"):
        from . import geometry
        from .data.datasets import read_rgb

        rgb = read_rgb(args.input)
        height, width = rgb.shape[:2]
        if args.depth is not None:
            import numpy as np

            depth = np.load(args.depth).astype("float32")
            if depth.shape != (height, width):
                raise SystemExit(f"--depth is {depth.shape}, the image is {(height, width)}: they must match")
        else:
            from .predict import Predictor

            predictor = Predictor(args.checkpoint, args.device, args.input_size)
            depth = predictor.predict(rgb)
            if predictor.mode == "relative":
                if not args.relative_ok:
                    raise SystemExit(
                        "this model predicts relative depth (up to scale and shift), so a metric 3D result is not "
                        "possible. Use a metric model, pass --depth with metric depth, or add --relative-ok for a "
                        "distorted, unitless visualisation."
                    )
                depth = geometry.relative_to_pseudo_depth(depth)
        k = (
            geometry.Intrinsics.from_focal(width, height, args.fx, args.fy)
            if args.fx
            else geometry.Intrinsics.from_hfov(width, height, args.hfov)
        )
        if args.command == "pointcloud":
            pts, cols = geometry.depth_to_points(depth, k, rgb, stride=args.stride, max_depth=args.max_depth)
            geometry.write_ply(args.output, pts, cols)
            print(f"wrote {len(pts)} points to {args.output}")
        else:
            import cv2

            normals, valid = geometry.depth_to_normals(depth, k)
            args.output.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(
                str(args.output), cv2.cvtColor(geometry.normals_to_rgb(normals, valid), cv2.COLOR_RGB2BGR)
            )
            if args.save_npy:
                import numpy as np

                np.save(args.output.with_suffix(".npy"), normals)
            print(f"wrote {args.output} ({100 * valid.mean():.0f}% of pixels have a valid normal)")

    elif args.command == "hub-prepare":
        from .zoo import prepare_hub_folder

        hub_metrics = json.loads(args.metrics.read_text(encoding="utf-8")) if args.metrics else None
        out = prepare_hub_folder(
            args.checkpoint, args.output, args.name, args.dataset, hub_metrics, repo_hint=args.repo
        )
        print(
            f"wrote {out}/ (model.pt, config.json, README.md). Upload: huggingface-cli upload {args.repo or 'OWNER/REPO'} {out} ."
        )

    elif args.command == "info":
        from .config import MODEL_PRESETS
        from .zoo import MODEL_ZOO

        for name, spec in MODEL_PRESETS.items():
            print(
                f"edepth-{name}: encoder={spec['encoder']} features={spec['features']} out_channels={spec['out_channels']}"
            )
        print("published models: " + (", ".join(sorted(MODEL_ZOO)) or "none yet"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
