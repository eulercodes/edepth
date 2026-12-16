import importlib.util
from pathlib import Path

import pytest

_spec = importlib.util.spec_from_file_location(
    "changelog_notes", Path(__file__).resolve().parent.parent / "scripts" / "changelog_notes.py"
)
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)

SAMPLE = """# Changelog

## [Unreleased]

## [2.0.1] - 2026-12-20

### Fixed
- a bug

## [2.0.0] - 2026-12-15

### Added
- everything
"""


def test_extracts_only_the_requested_section():
    out = _mod.extract(SAMPLE, "2.0.1")
    assert "a bug" in out and "everything" not in out


def test_last_section_and_missing_version():
    assert "everything" in _mod.extract(SAMPLE, "2.0.0")
    with pytest.raises(SystemExit):
        _mod.extract(SAMPLE, "9.9.9")


def test_real_changelog_has_current_version():
    from edepth import __version__

    text = (Path(__file__).resolve().parent.parent / "CHANGELOG.md").read_text(encoding="utf-8")
    assert _mod.extract(text, __version__).strip()
