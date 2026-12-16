# Sharing and loading models

## Loading

`edepth.from_pretrained(ref)` and every `--checkpoint` option of the CLI accept three kinds of reference:

| reference | example |
|---|---|
| a checkpoint file | `runs/nyu/best.pt` |
| a name in the model zoo (`edepth.zoo.MODEL_ZOO`) | *none published yet* |
| a Hugging Face Hub repo | `owner/repo` or `owner/repo:other_file.pt` (default file: `model.pt`) |

```python
from edepth import edepth

model = edepth.from_pretrained("owner/edepth-s-metric-indoor").eval()
```

```bash
edepth predict --checkpoint owner/edepth-s-metric-indoor --input photo.jpg
```

Checkpoints are loaded with `torch.load(weights_only=True)`, so a downloaded file cannot execute code on load. Hub
downloads are cached by `huggingface_hub`. Zoo entries carry a sha256 that is verified after download.

**The zoo is empty.** No edepth model has been trained and published, so there is nothing to download yet.

## Publishing a model you trained

```bash
edepth eval --config cfg.yaml --checkpoint runs/nyu/best.pt > metrics.json     # optional but recommended
edepth hub-prepare --checkpoint runs/nyu/best.pt -o hub/edepth-s-metric-indoor \
    --name edepth-s-metric-indoor --dataset "NYU Depth v2" --metrics metrics.json \
    --repo owner/edepth-s-metric-indoor
huggingface-cli upload owner/edepth-s-metric-indoor hub/edepth-s-metric-indoor .
```

`hub-prepare` writes `model.pt`, `config.json` and a `README.md` model card with the Hub metadata block. If you pass no
`--metrics` the card says **"Not evaluated"** rather than leaving the accuracy blank; it never invents numbers.

Then register the model in `src/edepth/zoo.py`, in the same commit as the release that announces it:

```python
MODEL_ZOO = {
    "edepth-s-metric-indoor": ZooEntry("owner/edepth-s-metric-indoor", sha256="<sha256sum model.pt>"),
}
```

## Naming

`edepth-<size>-<task>`: size is `s`, `b` or `l`; task is `rel` (relative disparity), `metric-indoor` or `metric-outdoor`.

## Video smoothing

`edepth predict --input clip.mp4 --smooth 0.8` aligns every frame to the previous smoothed output and blends them
(`smooth` is the weight of the past). It removes the scale flicker of relative models, resets at scene cuts and needs no
extra model. It is a post-process: fast motion and disocclusions are not handled, and it has been tested on synthetic
sequences only, not on real footage with a trained model.
