#!/usr/bin/env bash
# One-shot GitHub repository setup for edepth. Needs the GitHub CLI, logged in:  gh auth login
# Usage: scripts/github_setup.sh [owner/repo]        (default: eulercodes/edepth)
set -euo pipefail
REPO="${1:-eulercodes/edepth}"

DESC="Monocular depth estimation in PyTorch: DINOv2 encoder + Dense Prediction Transformer decoder, relative (affine-invariant) and metric depth, ONNX export."

gh repo edit "$REPO" \
  --description "$DESC" \
  --enable-issues \
  --enable-discussions \
  --enable-wiki=false \
  --enable-projects=false \
  --delete-branch-on-merge \
  --enable-squash-merge \
  --enable-merge-commit=false \
  --enable-rebase-merge=false \
  --enable-secret-scanning \
  --enable-secret-scanning-push-protection

# Topics (GitHub allows at most 20; lowercase, hyphens only)
for t in depth-estimation monocular-depth-estimation computer-vision deep-learning pytorch \
         vision-transformer dinov2 dpt metric-depth onnx nyu-depth-v2 kitti 3d-vision; do
  gh repo edit "$REPO" --add-topic "$t"
done

# Issue labels used by the templates (-f updates them if they already exist)
gh label create "bug"          -R "$REPO" -f -c d73a4a -d "Something is broken"
gh label create "enhancement"  -R "$REPO" -f -c a2eeef -d "New feature or improvement"
gh label create "question"     -R "$REPO" -f -c d876e3 -d "Usage question"
gh label create "dataset"      -R "$REPO" -f -c 0e8a16 -d "Dataset loading / formats"
gh label create "good first issue" -R "$REPO" -f -c 7057ff -d "Good for newcomers"
gh label create "dependencies" -R "$REPO" -f -c 0366d6 -d "Dependency updates"

cat <<'MSG'

Done. Two things the gh CLI cannot do - finish them in the browser:
  1. Social preview image: Settings -> General -> Social preview -> Upload  docs/assets/social-preview.png
  2. (Optional) Settings -> Branches -> add a protection rule for main requiring the CI check.
MSG
