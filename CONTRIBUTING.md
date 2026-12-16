# Contributing

Thanks for helping! Small, focused pull requests are easiest to review.

## Setup

```bash
git clone https://github.com/<you>/edepth.git && cd edepth
python -m venv .venv && . .venv/bin/activate
pip install -e ".[dev,onnx]"
pytest                          # CPU only, offline, no pretrained weights needed
ruff check . && ruff format .
mypy src                        # type check
pytest -m network               # optional: real pretrained weights (needs internet)
```

## Ground rules

- **Tests drive the real path.** Add a test next to the code you change. Loss/metric changes need a numpy reference or
  an invariance property (see `tests/test_losses.py`, `tests/test_metrics.py`). Tests must run on CPU, offline, fast;
  use the tiny `vit_tiny_patch16_224` fixtures, never download weights.
- **No claims without evidence.** Do not add benchmark numbers to docs unless the run is reproducible from a config in
  `configs/` and you include the command and commit hash.
- **Keep it small.** Prefer deleting code to adding options. New datasets: write a file list, not a class.
- **Cite the literature** for algorithmic choices (docs/LITERATURE.md).
- Public behaviour changes go in `CHANGELOG.md` under *Unreleased*. Commit style and release steps: [docs/RELEASING.md](docs/RELEASING.md).

## Pull requests

1. Branch from `main`; one topic per PR.
2. CI must pass (`ruff`, `mypy`, `pytest` on Python 3.10 - 3.12, Docker build).
3. Describe *why*, not just *what*; link the issue.
4. By contributing you agree your work is released under the project's [MIT license](LICENSE).

## Reporting bugs

Use the bug-report template; include `edepth --version`, `python -c "import torch, timm; print(torch.__version__, timm.__version__)"`,
the exact command or config, and the full traceback.
