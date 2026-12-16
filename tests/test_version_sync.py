"""Every place that states the version must agree with ``edepth.__version__`` (scripts/release.sh keeps them in sync)."""

import re
from pathlib import Path

from edepth import __version__

ROOT = Path(__file__).resolve().parent.parent


def test_citation_cff_version():
    text = (ROOT / "CITATION.cff").read_text(encoding="utf-8")
    assert re.search(rf"^version: {re.escape(__version__)}$", text, re.M)


def test_readme_bibtex_version():
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    assert f"version = {{{__version__}}}" in text


def test_changelog_has_current_version():
    text = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    assert f"## [{__version__}]" in text
