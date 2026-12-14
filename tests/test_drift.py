"""Whole-fire drift check against ``tests/data/drift_reference.json`` (see drift_suite.py).

Regenerate after an intended change: ``uv run python tests/drift_suite.py --update``.
"""

import json

import pytest
import rasterio  # noqa: F401  (the data extra is required; fail loudly, never skip)
from drift_suite import CASES, REFERENCE, compare


@pytest.mark.parametrize("name", sorted(CASES))
def test_no_drift(name):
    ref = json.loads(REFERENCE.read_text())
    assert name in ref, f"{name} has no reference; run: uv run python tests/drift_suite.py --update"
    diffs = compare(name, CASES[name](), ref[name])
    assert not diffs, (
        "whole-fire results drifted from the reference:\n  "
        + "\n  ".join(diffs)
        + "\nIf the change is intended, run `uv run python tests/drift_suite.py --update` and "
        "explain why in the commit."
    )
