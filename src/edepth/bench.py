"""Latency / throughput micro-benchmark."""

from __future__ import annotations

import platform
import statistics
import time
from collections.abc import Sequence

import torch
from torch.utils.flop_counter import FlopCounterMode

from .models import count_parameters, edepth


@torch.no_grad()
def benchmark(
    model: edepth,
    height: int = 518,
    width: int = 518,
    batch_size: int = 1,
    device: str = "cpu",
    warmup: int = 3,
    iters: int = 10,
    fp16: bool = False,
) -> dict[str, float]:
    """Time forward passes on random input.  Synchronises CUDA around every measurement."""
    dev = torch.device(device)
    model = model.to(dev).eval()
    x = torch.randn(batch_size, 3, height, width, device=dev)

    def run() -> None:
        with torch.autocast(dev.type, dtype=torch.float16, enabled=fp16 and dev.type == "cuda"):
            model(x)
        if dev.type == "cuda":
            torch.cuda.synchronize()

    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    for _ in range(warmup):
        run()
    times = []
    for _ in range(iters):
        t0 = time.perf_counter()
        run()
        times.append((time.perf_counter() - t0) * 1000.0)
    times.sort()
    out = {
        "latency_ms_mean": statistics.fmean(times),
        "latency_ms_p50": times[len(times) // 2],
        "latency_ms_p95": times[min(len(times) - 1, int(0.95 * len(times)))],
        "fps": 1000.0 * batch_size / statistics.fmean(times),
        **{f"params_{k}_M": v / 1e6 for k, v in count_parameters(model).items()},
    }
    if dev.type == "cuda":
        out["peak_mem_MB"] = torch.cuda.max_memory_allocated() / 2**20
    return out


@torch.no_grad()
def count_flops(model: edepth, height: int, width: int) -> dict[str, float]:
    """Forward-pass cost in GFLOPs (2 x multiply-accumulates of matmul / conv ops) at ``height`` x ``width``.

    Returns the total and the encoder / decoder split.  Element-wise ops are not counted, so the
    figures are comparable with the usual "GFLOPs" of ViT and CNN papers.
    """
    model = model.cpu().eval()
    x = torch.randn(1, 3, height, width)
    with FlopCounterMode(display=False) as total:
        feats = model.encoder(x)
    enc = total.get_total_flops()
    with FlopCounterMode(display=False) as dec_counter:
        model.decoder(feats, out_size=(height, width))
    dec = dec_counter.get_total_flops()
    return {"gflops": (enc + dec) / 1e9, "gflops_encoder": enc / 1e9, "gflops_decoder": dec / 1e9}


def hardware_description() -> str:
    return f"{platform.processor() or platform.machine()}, {torch.get_num_threads()} torch threads, torch {torch.__version__.split('+')[0]}"


def benchmark_grid(
    presets: Sequence[str] = ("s", "b", "l"),
    sizes: Sequence[int] = (224, 308, 518),
    device: str = "cpu",
    iters: int = 5,
    warmup: int = 2,
) -> list[dict[str, float | str | int]]:
    """Latency, parameters and GFLOPs for every (preset, square input size) pair, random weights."""
    rows: list[dict[str, float | str | int]] = []
    for name in presets:
        model = edepth.from_preset(name, pretrained=False)
        params = {k: v / 1e6 for k, v in count_parameters(model).items()}
        for size in sizes:
            size = (size // model.encoder.patch_size) * model.encoder.patch_size
            res = benchmark(model, size, size, device=device, iters=iters, warmup=warmup)
            flops = count_flops(model, size, size)
            model.to(device)
            rows.append(
                {
                    "model": f"edepth-{name}",
                    "size": size,
                    "params_M": params["total"],
                    "gflops": flops["gflops"],
                    "gflops_decoder_share": flops["gflops_decoder"] / max(flops["gflops"], 1e-9),
                    "latency_ms_p50": res["latency_ms_p50"],
                    "fps": res["fps"],
                }
            )
    return rows


def grid_to_markdown(rows: Sequence[dict[str, float | str | int]], hardware: str) -> str:
    head = "| model | input | params (M) | GFLOPs | decoder share | latency p50 (ms) | FPS |\n|---|---|---:|---:|---:|---:|---:|\n"
    body = "".join(
        f"| {r['model']} | {r['size']}x{r['size']} | {r['params_M']:.1f} | {r['gflops']:.1f} | "
        f"{100 * float(r['gflops_decoder_share']):.0f}% | {r['latency_ms_p50']:.0f} | {r['fps']:.1f} |\n"
        for r in rows
    )
    return f"Measured on: {hardware}. Batch size 1, fp32, random weights (latency does not depend on weights).\n\n{head}{body}"
