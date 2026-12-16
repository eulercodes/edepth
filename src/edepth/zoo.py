"""Model zoo: resolve a model reference to a checkpoint, and package a checkpoint for the Hugging Face Hub.

A *reference* is one of

* a path to a ``.pt`` file written by ``edepth.save`` / the trainer,
* a name in :data:`MODEL_ZOO` (published reference models),
* ``"owner/repo"`` or ``"owner/repo:filename"`` on the Hugging Face Hub (default file ``model.pt``).

``MODEL_ZOO`` is **empty on purpose**: no edepth model has been trained and published yet.  Add an
entry (with the file's sha256) in the same commit that publishes the weights.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from .config import config_to_dict
from .models import edepth

DEFAULT_FILENAME = "model.pt"


@dataclass(frozen=True)
class ZooEntry:
    repo_id: str
    filename: str = DEFAULT_FILENAME
    sha256: str | None = None  # verified after download when set
    description: str = ""


MODEL_ZOO: dict[str, ZooEntry] = {}


def _hf_download(repo_id: str, filename: str, cache_dir: str | Path | None = None) -> str:
    from huggingface_hub import hf_hub_download

    return hf_hub_download(repo_id=repo_id, filename=filename, cache_dir=cache_dir)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def resolve_checkpoint(ref: str | os.PathLike, cache_dir: str | Path | None = None) -> Path:
    """Turn a model reference into a local checkpoint path (downloading if needed)."""
    path = Path(ref)
    if path.exists():
        return path
    text = str(ref)
    if text in MODEL_ZOO:
        entry = MODEL_ZOO[text]
        local = Path(_hf_download(entry.repo_id, entry.filename, cache_dir))
        if entry.sha256 and _sha256(local) != entry.sha256:
            raise RuntimeError(f"sha256 mismatch for '{text}' ({local}); delete the file and retry")
        return local
    repo, _, filename = text.partition(":")
    if repo.count("/") == 1 and not repo.startswith(("/", ".")) and "\\" not in repo:
        return Path(_hf_download(repo, filename or DEFAULT_FILENAME, cache_dir))
    known = ", ".join(sorted(MODEL_ZOO)) or "none published yet"
    raise FileNotFoundError(
        f"cannot resolve model '{text}': not a file, not a zoo name (available: {known}) and not "
        "an 'owner/repo' Hugging Face reference"
    )


def load_model(
    ref: str | os.PathLike, map_location: str | torch.device = "cpu", **config_overrides: Any
) -> edepth:
    """Load a model from any reference accepted by :func:`resolve_checkpoint`."""
    return edepth.from_checkpoint(resolve_checkpoint(ref), map_location=map_location, **config_overrides)


# --------------------------------------------------------------------------- Hub packaging
_CARD = """---
license: {license}
library_name: edepth
pipeline_tag: depth-estimation
tags:
  - depth-estimation
  - monocular-depth
  - dinov2
  - edepth
---

# {name}

{description}

- **Architecture:** {encoder} encoder + DPT decoder ({params:.1f} M parameters)
- **Output:** {output}
- **Trained on:** {dataset}
- **Code:** https://github.com/eulercodes/edepth (version {version} wrote this file)

## Usage

```python
from edepth import edepth

model = edepth.from_pretrained("{repo_hint}").eval()
```

```bash
edepth predict --checkpoint {repo_hint} --input photo.jpg --output out/
```

## Evaluation

{evaluation}

## Limitations

{limitations}
"""


def _format_metrics(metrics: dict[str, Any] | None, dataset: str) -> str:
    if not metrics:
        return "Not evaluated: no metrics were supplied when this card was generated. Do not assume any accuracy."
    rows = "\n".join(
        f"| {k} | {v:.4f} |" if isinstance(v, (int, float)) else f"| {k} | {v} |" for k, v in metrics.items()
    )
    return f"Evaluated with `edepth eval` on {dataset}.\n\n| metric | value |\n|---|---:|\n{rows}"


def prepare_hub_folder(
    checkpoint: str | Path,
    out_dir: str | Path,
    name: str,
    dataset: str = "not specified",
    metrics: dict[str, Any] | None = None,
    repo_hint: str | None = None,
    description: str | None = None,
    license: str = "mit",
) -> Path:
    """Create ``out_dir`` with ``model.pt``, ``config.json`` and a ``README.md`` model card.

    The card states the evaluation honestly: without ``metrics`` it says the model was not evaluated.
    Upload the folder with ``huggingface-cli upload OWNER/REPO out_dir .``.
    """
    from . import __version__

    model = edepth.from_checkpoint(checkpoint)  # also validates the checkpoint
    cfg = model.config
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(checkpoint, out / DEFAULT_FILENAME)
    (out / "config.json").write_text(json.dumps(config_to_dict(cfg), indent=2), encoding="utf-8")
    if cfg.mode == "metric":
        output = f"metric depth in metres, bounded to [{cfg.min_depth}, {cfg.max_depth}]"
    else:
        output = "relative inverse depth (disparity), defined up to scale and shift per image"
    (out / "README.md").write_text(
        _CARD.format(
            license=license,
            name=name,
            description=description or f"{name}: monocular depth estimation model for the edepth library.",
            encoder=cfg.encoder,
            params=model.num_parameters() / 1e6,
            output=output,
            dataset=dataset,
            version=__version__,
            repo_hint=repo_hint or f"OWNER/{name}",
            evaluation=_format_metrics(metrics, dataset),
            limitations=(
                "Monocular depth is ambiguous. Relative models need alignment before metric use; metric models "
                "are only reliable for scenes and cameras similar to their training data."
            ),
        ),
        encoding="utf-8",
    )
    return out
