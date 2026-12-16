# Edge deployment

edepth exports to **one** interchange format, ONNX. Everything else (TensorRT, CoreML, TFLite, OpenVINO, ncnn)
converts from that file with the vendor's own tool. v1 advertised all of those exporters without verifying any of them;
here every file we produce is checked against the PyTorch output before the command succeeds.

## Export

```bash
edepth export --checkpoint model.pt -o model.onnx --size 308 308                              # fp32
edepth export --checkpoint model.pt -o model.fp16.onnx --size 308 308 --precision fp16
edepth export --checkpoint model.pt -o model.int8.onnx --size 308 308 --precision int8-dynamic
edepth export --checkpoint model.pt -o model.int8s.onnx --size 308 308 \
    --precision int8-static --calibration-dir path/to/images --calibration-samples 64
```

The spatial size is fixed per file (a multiple of the patch size, 14 for DINOv2); batch size is dynamic. Export one file
per resolution you need.

| precision | what it does | needs data | use it for |
|---|---|---|---|
| `fp32` | plain export; must match PyTorch within `atol` | no | reference, servers |
| `fp16` | weights and ops in half precision, fp32 inputs/outputs | no | GPUs, NPUs, phones with fp16 hardware |
| `int8-dynamic` | int8 weights for the ViT's linear layers, activations quantised at run time | no | CPUs; the easy first try |
| `int8-static` | int8 weights **and** activations (QDQ), calibrated on your images | 32-128 representative images | smallest model, int8 accelerators |

## What was measured (and what was not)

`edepth-s`, 308 x 308, random weights, ONNX Runtime 1.29 on a 2-thread CPU container:

| precision | file size | ORT CPU latency (p50) | mean relative error vs fp32 |
|---|---:|---:|---:|
| fp32 | 98.8 MB | 318 ms | 0 |
| fp16 | 49.6 MB | 976 ms | 1e-4 |
| int8-dynamic | 34.8 MB | 200 ms | ~0 |
| int8-static | 27.0 MB | 225 ms | 1.5e-3 |

Read this carefully:

- **Sizes are real.** fp16 halves the file, int8 is 2.8-3.7x smaller.
- **fp16 is slower on CPU** (ONNX Runtime emulates half precision there). Use it where the hardware has fp16 units; it
  is not a CPU speed-up.
- **int8-dynamic is about 1.6x faster than fp32 on this CPU**, int8-static is similar. Speed on a phone, Jetson or NPU
  has *not* been measured.
- For this input size the PyTorch fp32 model (148 ms, see [BENCHMARKS.md](BENCHMARKS.md)) was faster than ONNX
  Runtime fp32 (318 ms) on this machine, so measure on the target before assuming ONNX is the fast path.
- **Accuracy was not measured.** The models are untrained, so their outputs are nearly constant and the error column only
  shows the conversion is not broken. Whether int8 costs 0.1% or 5% AbsRel on a trained model has to be checked with
  `edepth eval` on the converted model's source checkpoint and on your own data. Calibrate `int8-static` on images that
  look like your deployment domain; that is the usual cause of a bad int8 model.

## The built-in safety check

After conversion the file is run in ONNX Runtime on random input and compared with PyTorch. The command fails (and the
file should not be used) if:

- `fp32`: max absolute difference > `atol` (1e-3);
- others: mean relative error > 5%, or, when the output is not nearly constant, correlation with the PyTorch output < 0.98.

This catches broken conversions, not slow accuracy erosion. See the last bullet above.

## Converting further (not tested here)

These are the standard routes from an ONNX file; none has been run on edepth output:

```bash
trtexec --onnx=model.fp16.onnx --fp16 --saveEngine=model.plan        # NVIDIA TensorRT
ovc model.onnx                                                         # Intel OpenVINO
```

For CoreML and TFLite, convert with `coremltools` / `onnx2tf`; ViT attention and resize ops are the usual trouble spots.

## Making edepth smaller still

Resolution is the biggest lever ([BENCHMARKS.md](BENCHMARKS.md)): halving the side length cuts compute about 4x.
Below that, a smaller model needs a smaller backbone or distillation from `l` into `s`; see the roadmap in the README.
