"""The README is also the PyPI long description, where relative links and images are broken."""

import re
from pathlib import Path

README = Path(__file__).resolve().parent.parent / "README.md"


def test_readme_has_no_relative_links():
    text = README.read_text(encoding="utf-8")
    bad = [
        m.group(2)
        for m in re.finditer(r'(\]\(|src="|href=")([^)"]+)', text)
        if not m.group(2).startswith(("http://", "https://", "#", "mailto:"))
    ]
    assert not bad, f"use absolute URLs so the page renders on PyPI: {bad}"
