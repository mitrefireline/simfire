"""CLI argument checks: ignored option combinations, counts and dates are usage errors."""

import datetime as dt

import pytest
from simfire import cli


def usage_error(argv: list[str], capsys) -> str:
    with pytest.raises(SystemExit) as e:
        cli.main(argv)
    assert e.value.code == 2  # argparse usage error, before any work or network
    return capsys.readouterr().err


@pytest.mark.parametrize(
    "argv, flag",
    [
        (["run", "--scenario", "x", "--size", "64"], "--size"),
        (["run", "--rh", "30"], "--rh"),
        (["run", "--date", "02-29"], "--date"),
        (["export-web", "--scenario", "x", "--year", "2021"], "--year"),
        (["export-web", "--scenario", "x", "--name", "n"], "--name"),
        (["export-web", "--replay", "x", "--ignite", "1,2"], "--ignite"),
        (["export-web", "--scenario", "x", "--weather-model", "hrrr"], "--weather-model"),
        (["replay", "--only", "a"], "--only"),
        (["replay", "--set", "holdout", "--fire", "Dixie"], "--fire"),
        (["replay", "--set", "holdout", "--start", "perimeter"], "--start"),
        (["replay", "--scenario", "x", "--save-scenario", "y"], "--save-scenario"),
        (["replay", "--mitigations", "mapped"], "--mitigations"),
        (["replay", "--perimeters", "burnmd"], "--perimeters"),
        (["replay", "--burnmd", "Nevada/2020/Poodle", "--fire", "Dixie"], "--fire"),
        (["replay", "--set", "holdout", "--burnmd", "Nevada/2020/Poodle"], "--burnmd"),
    ],
)
def test_ignored_options_are_rejected(argv, flag, capsys):
    err = usage_error(argv, capsys)
    assert f"{flag} would be ignored" in err


@pytest.mark.parametrize(
    "argv",
    [
        ["replay", "--seeds", "0"],
        ["replay", "--seeds", "-1"],
        ["rl-baselines", "--seeds", "0"],
        ["rl-bench", "--seeds", "0"],
    ],
)
def test_zero_seeds_rejected(argv, capsys):
    assert "must be at least 1" in usage_error(argv, capsys)


def test_dates():
    # Day of year in a non-leap year, as before; Feb 29 sits between Feb 28 and Mar 1.
    for text in ("01-01", "02-28", "03-01", "07-15", "12-31"):
        month, day = map(int, text.split("-"))
        assert cli.month_day(text) == dt.date(2025, month, day).timetuple().tm_yday
    assert cli.month_day("02-28") < cli.month_day("02-29") < cli.month_day("03-01")


@pytest.mark.parametrize("text", ["02-30", "13-01", "0715", "07-15-2024", "x"])
def test_bad_dates_are_usage_errors(text, capsys):
    err = usage_error(["run", "--moisture-model", "--date", text], capsys)
    assert "expected MM-DD" in err


def test_feb_29_runs(tmp_path):
    out = tmp_path / "f.png"
    argv = ["run", "--size", "32", "--hours", "0.2", "--moisture-model", "--date", "02-29"]
    assert cli.main([*argv, "--out", str(out)]) == 0
    assert out.stat().st_size > 0


def test_fetch_and_export_slugify_names(tmp_path, monkeypatch):
    from simfire import Scenario

    seen = {}

    def fake_from_landfire(bbox, *, name=None, **kw):
        seen["name"] = name
        return Scenario.procedural(8, 8)

    monkeypatch.setattr(Scenario, "from_landfire", staticmethod(fake_from_landfire))
    bbox = ["-120", "35", "-119.9", "35.1"]
    cli.main(["fetch", "--bbox", *bbox, "--name", "Lower Sugarloaf/2025", "--out", str(tmp_path)])
    assert seen["name"] == "lower-sugarloaf-2025"

    scn = Scenario.procedural(8, 8)
    scn.name = "My Scenario #1"
    scn.save(tmp_path / "s")
    cli.main(["export-web", "--scenario", str(tmp_path / "s"), "--out", str(tmp_path / "web")])
    assert (tmp_path / "web" / "my-scenario-1.json").exists()


def test_export_web_replay_refresh_reaches_fetch(tmp_path, monkeypatch):
    from simfire.data import fires

    seen = {}

    def fake_fetch(fire, **kw):
        seen.update(kw)
        raise fires.FireDataError("stop here")

    monkeypatch.setattr(fires, "fetch", fake_fetch)
    with pytest.raises(fires.FireDataError, match="stop here"):
        cli.main(["export-web", "--replay", "Post", "--refresh", "--out", str(tmp_path)])
    assert seen["refresh"] is True
