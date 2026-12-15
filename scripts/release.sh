#!/usr/bin/env bash
# Cut a release: bump the version, date the changelog, commit, tag. Pushes nothing.
#   scripts/release.sh 2.0.1
set -euo pipefail
VER="${1:?usage: scripts/release.sh X.Y.Z}"
[[ "$VER" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]] || { echo "version must look like 1.2.3" >&2; exit 1; }
cd "$(git rev-parse --show-toplevel)"
[[ -z "$(git status --porcelain)" ]] || { echo "working tree is not clean" >&2; exit 1; }
git rev-parse "v$VER" >/dev/null 2>&1 && { echo "tag v$VER already exists" >&2; exit 1; }
grep -q '^## \[Unreleased\]' CHANGELOG.md || { echo "CHANGELOG.md has no [Unreleased] section" >&2; exit 1; }

echo "__version__ = \"$VER\"" > src/edepth/_version.py
TODAY="$(date +%F)"
python3 - "$VER" "$TODAY" <<'PY'
import sys, re
ver, today = sys.argv[1:]
p = "CHANGELOG.md"; s = open(p).read()
s = s.replace("## [Unreleased]", f"## [Unreleased]\n\n## [{ver}] - {today}", 1)
open(p, "w").write(s)
PY

git add src/edepth/_version.py CHANGELOG.md
git commit -q -m "chore(release): v$VER"
git tag -a "v$VER" -m "edepth $VER"
echo "created commit and tag v$VER. Publish with:"
echo "  git push origin HEAD && git push origin v$VER"
