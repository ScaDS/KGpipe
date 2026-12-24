"""Configuration hashes must keep matching published parameter search results."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from kgpipe.generation.space import legacy_config_hash

SNAPSHOTS = sorted((Path(__file__).parent.parent / "test_data" / "legacy_snapshots").glob("*.json"))


def test_published_snapshots_are_present():
    assert len(SNAPSHOTS) == 4


@pytest.mark.parametrize("path", SNAPSHOTS, ids=lambda path: path.stem[:12])
def test_hash_matches_the_published_file_name(path: Path):
    snapshot = json.loads(path.read_text(encoding="utf-8"))

    assert legacy_config_hash(snapshot) == path.stem
