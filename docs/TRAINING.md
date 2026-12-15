# Training guide

## Recipes

| Goal | Config | Loss | Notes |
|---|---|---|---|
| Relative depth (best generalisation) | `configs/nyu_relative.yaml` | `ssi` + 2 x `gm` | zoom augmentation allowed |
| Metric depth, indoor | `configs/nyu_metric.yaml` | `silog` | no zoom; 1 epoch with a frozen encoder first |
| Metric depth, driving | `configs/kitti_metric.yaml` | `silog` | file lists, Garg crop |
| Pipeline check on CPU | `configs/debug_cpu.yaml` | `ssi` + `gm` | tiny random model |

A good order for a new dataset: `debug_cpu.yaml` on ~20 images (loss must fall, `val/abs_rel` must improve), then
the real config with `train.epochs=1`, then the full run.

## What the trainer does

- **Param groups**: encoder / decoder x decay / no-decay. Encoder LR = `lr * encoder_lr_mult` (default 0.1). Biases,
  norm weights, position embeddings and the cls token get no weight decay.
- **Schedule**: linear warm-up (`optim.warmup_steps`, counted in optimiser steps), then cosine (or poly) to
  `min_lr_ratio`.
- **Precision**: `bf16` (default; falls back to `fp16` + GradScaler on GPUs without bf16) or `fp32`. The loss is always
  computed in fp32.
- **Accumulation**: `optim.accum_steps` micro-batches per optimiser step; DDP gradient sync is skipped on
  intermediate micro-batches.
- **Warm-up of the decoder**: `train.freeze_encoder_epochs=N` trains only the freshly initialised decoder for N
  epochs, then releases the encoder (DDP-safe: `find_unused_parameters` is enabled automatically).
- **Checkpoints** (`<out_dir>/`): `last.pt` every epoch, `epoch_NNN.pt` every `save_every` (newest `keep_last`
  kept), `best.pt` by `train.monitor` (default `abs_rel`, lower is better; `monitor_mode=max` for `d1`). Writes are
  atomic. A checkpoint contains the model, optimiser, scheduler, scaler, epoch, step, best score and the full
  config, and loads with `weights_only=True`.
- **Resume**: `train.resume=auto` (continues from `<out_dir>/last.pt` if it exists) or a path. RNG state is not
  restored, so a resumed run is statistically but not bit-for-bit identical.
- **Logs**: `<out_dir>/metrics.jsonl` (one JSON object per epoch), `<out_dir>/config.yaml` (the resolved config).
  Plot them with anything; there is no bundled dashboard.
- **Multi-GPU**: `torchrun --nproc_per_node=N -m edepth.cli train -c cfg.yaml`. Validation is sharded and the metric
  sums are all-reduced.

## Tips

- Crop sizes must be multiples of the patch size (14 for DINOv2). The default 392 x 518 is 28 x 37 patches.
- Relative models are supervised on `1/depth`. If your ground truth is already relative disparity, remove the
  conversion in `train.make_target`.
- For metric models set `model.min_depth` / `model.max_depth` to the range of your data; the output can never leave it.
- Sparse LiDAR ground truth works (masks are per image); expect to lower the learning rate and use `silog` only.
- Evaluate with `edepth eval` at the resolution you will deploy at (`--input-size`).
- NaN loss raises `FloatingPointError` on the spot instead of silently corrupting the run.
