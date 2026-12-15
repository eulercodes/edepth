# Migrating from edepth 1.x

2.0 is a rewrite, not an upgrade: there is no compatibility layer.

| 1.x | 2.0 |
|---|---|
| `python run.py <subcommand>` | `edepth train / eval / predict / export / benchmark` |
| `from models.edepth import edepth` | `from edepth import EDepth` (`EDepth.from_preset("s")`) |
| `.pth` checkpoints | not loadable: the 1.x model could not produce valid depth maps, and its layers differ. `EDepth.from_checkpoint` raises a clear error. Retrain. |
| `configs.config.ModelConfig`, `OptimizerConfig`, ... + `config_loader` | `edepth.config` dataclasses + YAML in `configs/` |
| `logger.setup_logging(__file__)` | standard `logging`; `edepth -v` for debug output |
| NYU / KITTI / Unreal / ENRICH dataset classes | one `DepthDataset`, `folder` or `filelist` layout ([DATASETS.md](DATASETS.md)) |
| `inference` with vertical flip / rotation TTA | `--flip-tta` (horizontal flip only) |
| Streamlit dashboard | `runs/<name>/metrics.jsonl` |
| TensorRT / OpenVINO / CoreML / quantised export | `edepth export` (ONNX, parity-checked); convert the ONNX with vendor tools |
| `build.sh`, `docker-compose.yml` | `Dockerfile` (see below), `pip install -e .` |

Docker:

```bash
docker build -t edepth .                      # CPU image
docker run --rm -v "$PWD:/work" edepth predict --checkpoint /work/best.pt -i /work/photo.jpg -o /work/out
# GPU: build with a CUDA base, e.g.
docker build --build-arg BASE=pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime -t edepth:gpu .
```

If you depended on a 1.x behaviour that is not listed here, open an issue.
