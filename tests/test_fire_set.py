import datetime as dt
import math
import re

import pytest
from simfire import replay
from simfire.data import fire_set, fires

IRWIN = re.compile(r"^[0-9A-F]{8}(-[0-9A-F]{4}){3}-[0-9A-F]{12}$")


@pytest.mark.parametrize("name", sorted(fire_set.SETS))
def test_fire_sets_are_well_formed(name):
    entries = fire_set.get(name)
    assert len({f.key for f in entries}) == len(entries)
    assert len({f.irwin_id for f in entries}) == len(entries)
    for f in entries:
        assert IRWIN.match(f.irwin_id), f.key
        assert fires.canonical_irwin(f.irwin_id) == f.irwin_id
        assert fires.slug(f.key) == f.key  # keys name output files
        assert f.key.endswith(f"-{f.year}") and f.discovered.startswith(str(f.year))
        assert f.start in ("origin", "perimeter")
        west, south, east, north = f.bbox
        assert -125 < west < east < -114 and 32 < south < north < 49.5, f.key
        # The landscape stays modest at 30 m.
        lat0 = math.radians((south + north) / 2)
        cols = (east - west) * 111_200 * math.cos(lat0) / 30
        rows = (north - south) * 111_200 / 30
        assert max(cols, rows) <= 1_550, f.key
    with pytest.raises(KeyError):
        fire_set.get("nope")


def test_fit_set_is_disjoint_from_the_holdout_set():
    """Calibration never sees a held-out fire, or a held-out fire's landscape."""
    fit, holdout = fire_set.get("fit"), fire_set.get("holdout")
    assert {f.irwin_id for f in fit}.isdisjoint(f.irwin_id for f in holdout)
    assert {f.key for f in fit}.isdisjoint(f.key for f in holdout)
    for a in fit:
        for b in holdout:
            overlap = (
                a.bbox[0] < b.bbox[2]
                and b.bbox[0] < a.bbox[2]
                and a.bbox[1] < b.bbox[3]
                and b.bbox[1] < a.bbox[3]
            )
            assert not overlap, (a.key, b.key)
    assert all(f.scored for f in fit)


def _perimeter(hours, acres):
    t = dt.datetime(2024, 6, 15, tzinfo=dt.UTC) + dt.timedelta(hours=hours)
    return fires.Perimeter(t, {"type": "Polygon", "coordinates": []}, acres)


def test_partial_perimeters_are_not_scored():
    ps = [_perimeter(h, a) for h, a in [(1, 100), (2, 400), (3, 5), (4, 380), (5, 150), (6, 900)]]
    kept, partial = replay.complete_perimeters(ps)
    assert [p.acres for p in kept] == [100, 400, 380, 900]  # refinements shrink a little
    assert [p.acres for p in partial] == [5, 150]


@pytest.mark.network
@pytest.mark.parametrize("name", sorted(fire_set.SETS))
def test_fire_set_records_resolve(tmp_path, name):
    for f in fire_set.get(name):
        rec = fires.fetch(f.irwin_id, cache_dir=tmp_path)
        assert rec.name.upper() == f.name.upper()
        assert rec.discovery.year == f.year
        if f.scored:
            assert len(replay.complete_perimeters(rec.perimeters)[0]) >= 3, f.key
