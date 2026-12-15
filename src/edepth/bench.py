"""Latency / throughput micro-benchmark."""

from __future__ import annotations

import statistics
import time

import torch

from .models import EDepth, count_parameters


@torch.no_grad()
def benchmark(
    model: EDepth,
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
