#!/usr/bin/env python3
"""Print the CHANGELOG.md section for one version (used by the release workflow).

python scripts/changelog_notes.py 2.0.0
"""

import re
import sys
from pathlib import Path


def extract(changelog: str, version: str) -> str:
    pattern = re.compile(rf"^## \[{re.escape(version)}\][^\n]*\n(.*?)(?=^## \[|\Z)", re.S | re.M)
    m = pattern.search(changelog)
    if not m or not m.group(1).strip():
        raise SystemExit(f"no (or empty) CHANGELOG.md section for version {version}")
    return m.group(1).strip() + "\n"


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: changelog_notes.py X.Y.Z")
    root = Path(__file__).resolve().parent.parent
    sys.stdout.write(extract((root / "CHANGELOG.md").read_text(encoding="utf-8"), sys.argv[1]))
