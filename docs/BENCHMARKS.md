# Benchmarks: size and speed

These are **cost** numbers (parameters, compute, latency). They say nothing about accuracy: no edepth model has been
trained on real data yet (see the README roadmap). Latency does not depend on the weights, so random-weight models give
valid speed figures.

Reproduce on your own machine:

```bash
edepth benchmark --grid --presets s b l --sizes 224 308 518 --markdown docs/BENCHMARKS.md   # CPU
edepth benchmark --grid --device cuda --iters 20                                            # GPU
```

## CPU reference (a 2-thread cloud container, not a desktop CPU)

Measured on: x86_64, 2 torch threads, torch 2.15.0. Batch size 1, fp32, random weights (latency does not depend on weights).

| model | input | params (M) | GFLOPs | decoder share | latency p50 (ms) | FPS |
|---|---|---:|---:|---:|---:|---:|
| edepth-s | 224x224 | 25.9 | 16.9 | 28% | 84 | 12.0 |
| edepth-s | 308x308 | 25.9 | 34.0 | 26% | 148 | 6.8 |
| edepth-s | 518x518 | 25.9 | 118.5 | 21% | 473 | 2.1 |
| edepth-b | 224x224 | 101.9 | 63.2 | 27% | 257 | 3.9 |
| edepth-b | 308x308 | 101.9 | 123.4 | 26% | 474 | 2.1 |
| edepth-b | 518x518 | 101.9 | 393.6 | 23% | 1461 | 0.7 |
| edepth-l | 224x224 | 342.5 | 220.6 | 27% | 832 | 1.2 |
| edepth-l | 308x308 | 342.5 | 427.3 | 26% | 1504 | 0.7 |
| edepth-l | 518x518 | 342.5 | 1327.2 | 24% | 4800 | 0.2 |


## Reading the table

- **Resolution is the main cost lever.** Tokens scale with the image area, so going from 308 to 518 px costs about 3.5x
  the compute for `s`. Halving the side length is worth far more than choosing a smaller preset.
- **The decoder is 21-28% of the compute**, not the bulk of it. A lighter decoder would help edge speed, but at most by
  about a quarter; the encoder dominates.
- **`s` is already small** (25.9M parameters: about 21M encoder + 5M decoder). Models below that need a different
  backbone, not a smaller DPT.
- Input sizes are multiples of the patch size (14), so 224/308/518 are exact.
- Numbers from a shared container are noisy (~10-20%). Use them for ratios between rows, not as absolute claims.
  GPU and phone figures are not included because they have not been measured.
