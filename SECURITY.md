# Security policy

## Supported versions

Only the latest 2.x release receives fixes.

## Reporting a vulnerability

Please **do not open a public issue**. Use GitHub's private reporting:
*Security* tab -> *Report a vulnerability* ([direct link](https://github.com/eulercodes/edepth/security/advisories/new)).
Include a description, steps to reproduce and the affected version. You can expect an acknowledgement within a week.

## Scope notes

- Model checkpoints are loaded with `torch.load(..., weights_only=True)`, which refuses to unpickle arbitrary objects.
  Still, only load checkpoints from sources you trust; treat a loading error on a foreign file as a warning sign, not
  something to bypass.
- Datasets, images and videos are parsed by OpenCV; keep it updated when processing untrusted files.
