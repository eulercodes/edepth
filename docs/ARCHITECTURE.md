# Architecture

![architecture](assets/architecture.svg)

```
image (B,3,H,W) ──► snap H,W up to a multiple of the patch size p (bilinear, only if needed)
   │
   ▼
ViTEncoder (timm, dynamic position embeddings)
   │   4 tapped blocks, each -> feature map (B,C,H/p,W/p) + [CLS] token (B,C)
   ▼
Reassemble x4      readout ("project": concat [CLS], Linear+GELU)  ->  1x1 conv  ->  resample
   │                strides:  p/4 (ConvTranspose 4,4)   p/2 (ConvTranspose 2,2)   p (identity)   2p (3x3 conv, stride 2)
   ▼
3x3 conv to a common width (`features`)
   ▼
Fusion (RefineNet): deepest map -> [RCU -> upsample] -> + skip(RCU) -> [RCU -> upsample] -> ...  (3 skips, 4 upsamples)
   ▼
Head: 3x3 conv -> resize to the (snapped) input size -> 3x3 conv, ReLU -> 1x1 conv  -> logits (B,1,H,W)
   ▼
activation:  relative -> ReLU (disparity)      metric -> min * (max/min)^sigmoid  (log) or min + (max-min) * sigmoid (linear)
   ▼
resize back to the original (H, W) if it was snapped
```

## Components

**Encoder** (`models/encoder.py`). Any timm ViT with `forward_intermediates` works; the default is
`vit_small_patch14_dinov2` (S/B/L presets in `config.MODEL_PRESETS`). Four blocks are tapped, evenly spaced and ending
at the last block (12 blocks: 2, 5, 8, 11) unless `out_indices` says otherwise. Blocks after the last tapped one are
removed: they would receive no gradient, which breaks DDP and wastes compute. `dynamic_img_size=True` interpolates the
position embeddings to whatever grid the input implies.

**Decoder** (`models/decoder.py`). Follows DPT (Ranftl et al., 2021): *Reassemble* is the step that creates a
multi-scale pyramid out of a single-scale transformer; *fusion* blocks are RefineNet-style residual conv units that
merge coarse and fine levels. Each fusion stage upsamples to the explicit size of the next skip, so odd grids
(37 → 19 → 37) stay aligned instead of being off by a pixel. BatchNorm is off by default (DPT disables it for depth;
with small per-GPU batches it hurts).

**Output**. Relative mode ends in ReLU, so disparity is non-negative and larger means closer; its scale and shift are
unconstrained and are removed by the loss and by the evaluation protocol. Metric mode is bounded to
`[min_depth, max_depth]`. The default `depth_param="log"` spreads the sigmoid over log-depth, which gives constant
*relative* precision (the quantity SiLog and delta-accuracy measure); `linear` is the BTS-style alternative. The last
layer is initialised small so the network starts at mid-range (metric) or at ~1 (relative) rather than saturated.

**Sizes.** Head widths follow the public Depth Anything V2 S/B/L variants.

| preset | encoder | `features` | `out_channels` |
|---|---|---|---|
| `s` | `vit_small_patch14_dinov2` | 64 | 48, 96, 192, 384 |
| `b` | `vit_base_patch14_dinov2` | 128 | 96, 192, 384, 768 |
| `l` | `vit_large_patch14_dinov2` | 256 | 256, 512, 1024, 1024 |

Use `edepth benchmark --preset s --size 518 518` to measure parameters and latency on your hardware.

## Design decisions and trade-offs

- **timm instead of hooks or a vendored ViT.** Less code, the same weights, and a supported API. Cost: a lower bound on
  the timm version (`>=1.0.12`) and pinning behaviour that lives in a dependency.
- **Snap-and-resize instead of padding.** Padding to a multiple of 14 would add border artefacts that the ViT
  attends to; a sub-patch rescale is nearly lossless. Cost: sizes that are not multiples of 14 are slightly resampled.
- **Float32 head, mixed-precision body.** The activation runs in fp32 (`logits.float()`), so metric depth is not
  quantised by bf16 (8 bits of mantissa is ~0.4 % relative error, comparable to the metrics you want to measure).
- **No gradient checkpointing yet.** ViT-L at 518 x 518 needs a large GPU; `forward_intermediates` has no checkpointing
  hook in timm, so it would need a custom block loop. It is on the roadmap.
- **ONNX export is fixed-resolution.** The traced position-embedding interpolation is specific to one grid; export
  one file per resolution (batch size can stay dynamic). Anti-aliased bicubic is unavailable in ONNX, so export turns
  it off (and the parity check does the same for the PyTorch reference).

## Data flow contract

Dataset samples are dicts: `image (3,H,W)` float ImageNet-normalised, `depth (1,H,W)` float metres with 0 = invalid,
`mask (1,H,W)` bool, `name` str. The trainer converts depth to disparity (`1/depth` where valid) for relative models.
Losses take `pred, target, mask` and return a scalar; the composite returns `(total, {term: value})` for logging.
