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

python3 - "$VER" "$TODAY" <<'PY'
import re, sys
ver, today = sys.argv[1:]
p = "CITATION.cff"; s = open(p).read()
s = re.sub(r"^version: .*$", f"version: {ver}", s, flags=re.M)
s = re.sub(r"^date-released: .*$", f'date-released: "{today}"', s, flags=re.M)
open(p, "w").write(s)
p = "README.md"; s = open(p).read()
s = re.sub(r"(  version = \{)[^}]*(\},)", rf"\g<1>{ver}\g<2>", s)
s = re.sub(r"(  year    = \{)\d{4}(\},)", rf"\g<1>{today[:4]}\g<2>", s)
open(p, "w").write(s)
PY

git add src/edepth/_version.py CHANGELOG.md CITATION.cff README.md
git commit -q -m "chore(release): v$VER"
git tag -a "v$VER" -m "edepth $VER"
echo "created commit and tag v$VER. Publish with:"
echo "  git push origin HEAD && git push origin v$VER"
