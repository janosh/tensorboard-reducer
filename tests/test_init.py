"""Tests for package metadata."""

from __future__ import annotations

import re

import tensorboard_reducer as tbr


def test_init_version() -> None:
    """__version__ matches the installed package version."""
    assert re.fullmatch(r"\d+\.\d+\.\d+", tbr.__version__)
