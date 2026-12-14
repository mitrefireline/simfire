"""The scenario gallery (`simfire.gallery`, `web/gallery/`) and the spin-up encodings."""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import numpy as np
import pytest
from simfire import gallery
from simfire.data import fire_set, fires
from simfire.replay import decode_spinup, encode_spinup

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests" / "data" / "replay_post_2024"


@pytest.mark.parametrize("encoding", ["float32-le", "float32-palette"])
def test_spinup_encodings_round_trip_bit_for_bit(encoding):
    rng = np.random.default_rng(0)
    # Few distinct triples (as on a real landscape), with 10-h and 100-h values that go
    # down as well as up in palette order (negative differences wrap mod 2**32).
    palette = rng.uniform(0.02, 0.3, size=(50, 3)).astype(np.float32)
    dead = palette[rng.integers(0, 50, size=1000)]
    data, extra = encode_spinup(dead, encoding)
    spin = {"cells": 1000, "encoding": encoding, **extra}
    back = decode_spinup(data, spin)
    assert back.dtype == np.float32 and back.shape == (1000, 3)
    assert np.array_equal(back.view(np.uint32), dead.view(np.uint32))
    if encoding == "float32-palette":
        assert extra == {"palette": len(np.unique(dead, axis=0))}
        assert len(data) == 12 * extra["palette"] + 4 * 1000


def test_spinup_palette_rejects_bad_data():
    dead = np.full((10, 3), 0.1, np.float32)
    data, extra = encode_spinup(dead, "float32-palette")
    spin = {"cells": 10, "encoding": "float32-palette", **extra}
    with pytest.raises(ValueError, match="doesn't match"):
        decode_spinup(data[:-1], spin)
    bad = bytearray(data)
    bad[12 * extra["palette"]] = 7  # an index past the one-entry palette
    with pytest.raises(ValueError, match="outside the palette"):
        decode_spinup(bytes(bad), spin)
    with pytest.raises(ValueError, match="unknown spinup encoding"):
        encode_spinup(dead, "float16")


def test_gzip_bytes_has_no_name_or_time():
    blob = gallery.gzip_bytes(b"simfire" * 100)
    assert blob[:3] == b"\x1f\x8b\x08"
    assert blob[3] == 0  # flags: no file name, comment or extra field
    assert blob[4:8] == b"\0\0\0\0"  # mtime 0
    assert gzip.decompress(blob) == b"simfire" * 100


def _tiny_entries():
    return (
        gallery.Landscape(
            "tiny-land", "Tiny", "A procedural test landscape.", procedural=(48, 40, 3)
        ),
        gallery.Replay("tiny-post", "Tiny Post", fire_dir=str(FIXTURE), max_hours=24, max_side=96),
    )


def test_build_is_deterministic_and_offline(tmp_path):
    """Same input, same bytes: rerunning the generator changes nothing in git."""
    a = gallery.build(tmp_path / "a", _tiny_entries())
    b = gallery.build(tmp_path / "b", _tiny_entries())
    assert a == b
    files_a = sorted(p.name for p in (tmp_path / "a").iterdir())
    assert files_a == sorted(p.name for p in (tmp_path / "b").iterdir())
    for name in files_a:
        assert (tmp_path / "a" / name).read_bytes() == (tmp_path / "b" / name).read_bytes(), name
    assert files_a == [
        "index.json",
        "tiny-land.bin.gz",
        "tiny-land.json.gz",
        "tiny-post.bin.gz",
        "tiny-post.json.gz",
        "tiny-post.replay.bin.gz",
        "tiny-post.spinup.bin.gz",
    ]
    index = json.loads((tmp_path / "a" / "index.json").read_text())
    land, post = index
    assert (land["width"], land["height"], land["replay"]) == (48, 40, False)
    assert post["replay"] and max(post["width"], post["height"]) == 96
    assert post["bytes"] == sum(post["files"].values())
    meta = json.loads(gzip.decompress((tmp_path / "a" / "tiny-post.json.gz").read_bytes()))
    assert meta["about"] == post["about"]
    assert "NIFC WFIGS" in meta["about"] and "Open-Meteo" in meta["about"]
    assert "LANDFIRE" in meta["about"] and "cropped from 323 × 667" in meta["about"]
    spin = meta["replay"]["spinup"]
    assert meta["replay"]["format"] == "simfire-replay/2"
    assert spin["encoding"] == "float32-palette"
    raw = gzip.decompress((tmp_path / "a" / "tiny-post.spinup.bin.gz").read_bytes())
    dead = decode_spinup(raw, spin)
    assert dead.shape == (post["width"] * post["height"], 3) and np.isfinite(dead).all()
    # A rebuild replaces the gallery's own files and leaves anything else alone.
    (tmp_path / "a" / "stale.json.gz").write_bytes(b"x")
    (tmp_path / "a" / "README.md").write_text("kept")
    gallery.build(tmp_path / "a", _tiny_entries()[:1])
    left = sorted(p.name for p in (tmp_path / "a").iterdir())
    assert left == ["README.md", "index.json", "tiny-land.bin.gz", "tiny-land.json.gz"]


def test_manifest_uses_fit_fires_and_only_post_from_holdout():
    names = [e.name for e in gallery.GALLERY]
    assert len(set(names)) == len(names)
    assert all(fires.slug(n) == n for n in names)
    holdout = {f.key for f in fire_set.HOLDOUT}
    fit = {f.key for f in fire_set.FIT}
    for e in gallery.GALLERY:
        if isinstance(e, gallery.Replay):
            assert e.fire_set in ("fit", "holdout") and e.fire_dir is None
            assert e.name in (fit if e.fire_set == "fit" else holdout)
            assert e.fire_set == "fit" or e.name in gallery.HOLDOUT_ALLOWED
            assert e.max_side <= gallery.MAX_SIDE
    assert frozenset({"post-2024"}) == gallery.HOLDOUT_ALLOWED
    with pytest.raises(ValueError, match="held-out"):
        gallery.build("unused", (gallery.Replay("york-2023", "York", fire_set="holdout"),))


def test_checked_in_gallery_matches_the_manifest():
    """web/gallery is the generator's output for GALLERY, within the size budget."""
    d = ROOT / gallery.WEB_GALLERY
    index = json.loads((d / "index.json").read_text())
    assert [e["name"] for e in index] == [e.name for e in gallery.GALLERY]
    listed = {"index.json"}
    for e in index:
        assert max(e["width"], e["height"]) <= gallery.MAX_SIDE
        for name, size in e["files"].items():
            assert (d / name).stat().st_size == size, name
            listed.add(name)
    assert {p.name for p in d.iterdir()} == listed
    assert sum(e["bytes"] for e in index) <= 4_200_000
