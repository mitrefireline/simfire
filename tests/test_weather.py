"""Weather models: ERA5 (Open-Meteo archive) and HRRR (Open-Meteo Historical Forecast API).

``data/open_meteo_hrrr_post_2024-06-15.json`` is a real Historical Forecast API response
(HRRR, 34.80 N 118.85 W, 2024-06-15 UTC, the first day of the Post fire), recorded with
``weather.fetch_json(34.8, -118.85, date(2024, 6, 15), date(2024, 6, 15), model="hrrr")``.
"""

import dataclasses
import datetime as dt
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pytest
from simfire import replay
from simfire.data import weather

DATA = Path(__file__).parent / "data"
HRRR = DATA / "open_meteo_hrrr_post_2024-06-15.json"
POINT = (34.8, -118.85, dt.date(2024, 6, 15), dt.date(2024, 6, 15))


def test_hrrr_fixture_parses_with_the_same_20ft_reduction():
    data = json.loads(HRRR.read_text())
    wx = weather.HourlyWeather.from_open_meteo(data, "hrrr")
    assert wx.model == "hrrr"
    assert "HRRR" in wx.source["provider"] and "CC BY 4.0" in wx.source["provider"]
    assert len(wx.times) == 24
    assert wx.times[0] == dt.datetime(2024, 6, 15, tzinfo=dt.UTC)
    assert wx.wind_speed_10m == pytest.approx(data["hourly"]["wind_speed_10m"])
    assert wx.wind_speed_20ft == pytest.approx(wx.wind_speed_10m / 1.15)
    # HRRR's Gorman-area wind on the Post fire's first evening: strong and from the NNW.
    assert wx.wind_speed_10m[0] > 8 and 300 < wx.wind_from[0] < 360
    # The archive parser still defaults to ERA5 (bundles' weather.json).
    assert weather.HourlyWeather.from_open_meteo(data).model == "era5"
    with pytest.raises(ValueError, match="weather model must be one of"):
        weather.HourlyWeather.from_open_meteo(data, "gfs")


def test_each_model_has_its_own_cache_entry(tmp_path):
    era5 = weather.cache_path(*POINT, "era5", cache_dir=tmp_path)
    hrrr = weather.cache_path(*POINT, "hrrr", cache_dir=tmp_path)
    assert era5 != hrrr and era5.parent == hrrr.parent == tmp_path
    # ERA5's key is the one used before models existed, so existing caches stay valid.
    url, params = weather.request_params(*POINT, "era5")
    assert url == weather.ARCHIVE_URL and "models" not in params
    legacy = hashlib.sha256(json.dumps(params, sort_keys=True).encode()).hexdigest()[:16]
    assert era5.name == f"{legacy}.json"
    url, params = weather.request_params(*POINT, "hrrr")
    assert url == weather.HISTORICAL_FORECAST_URL and params["models"] == "gfs_hrrr"
    assert params["wind_speed_unit"] == "ms" and params["timezone"] == "GMT"

    # A cached HRRR response is read offline, and never served for an ERA5 request.
    shutil.copy(HRRR, hrrr)
    wx = weather.fetch(*POINT, model="hrrr", cache_dir=tmp_path)
    assert wx.model == "hrrr" and len(wx.times) == 24
    with pytest.raises(Exception, match="mark it network"):
        weather.fetch(*POINT, cache_dir=tmp_path)  # ERA5 isn't cached: it tries the network


def test_hrrr_gaps_and_early_dates_fail_loudly(tmp_path):
    data = json.loads(HRRR.read_text())
    data["hourly"]["wind_speed_10m"][5:8] = [None] * 3
    with pytest.raises(ValueError, match=r"hrrr returned gaps in \['wind_speed_10m'\]: 3 of 24"):
        weather.HourlyWeather.from_open_meteo(data, "hrrr")
    with pytest.raises(ValueError, match="2024-06-15 05:00 to 2024-06-15 07:00 UTC.*'era5'"):
        weather.HourlyWeather.from_open_meteo(data, "hrrr")
    # Before HRRR's archive starts the request is refused without a network call.
    early = (34.8, -118.85, dt.date(2017, 12, 25), dt.date(2018, 1, 5))
    with pytest.raises(ValueError, match="hrrr weather starts 2018-01-01"):
        weather.fetch(*early, model="hrrr", cache_dir=tmp_path)
    assert not list(tmp_path.iterdir())


def test_replay_uses_and_checks_the_configured_model(monkeypatch):
    fire, _, era5 = replay.load_bundle(DATA / "replay_post_2024")
    assert era5.model == "era5"
    seen = {}

    def fake_fetch(*args, **kw):
        seen.update(kw, args=args)
        return era5

    monkeypatch.setattr(weather, "fetch", fake_fetch)
    hrrr_cfg = replay.ReplayConfig(weather_model="hrrr")
    replay.fetch_weather(fire, hrrr_cfg)
    assert seen["model"] == "hrrr" and seen["args"] == replay.weather_request(fire, hrrr_cfg)
    replay.fetch_weather(fire)
    assert seen["model"] == "era5"
    # Weather from one model can't run under a config that names another.
    with pytest.raises(ValueError, match="weather_model is 'hrrr' but the weather given is"):
        replay.run(fire, None, era5, hrrr_cfg)
    hrrr = weather.HourlyWeather.from_open_meteo(json.loads(HRRR.read_text()), "hrrr")
    with pytest.raises(ValueError, match="weather_model is 'era5'"):
        replay.run(fire, None, hrrr, dataclasses.replace(hrrr_cfg, weather_model="era5"))


def test_diagnose_options_reach_the_report(capsys):
    from simfire import diagnose

    md = diagnose.markdown("fit", {}, 3, {"weather_model": "hrrr", "wind_model": "terrain"})
    assert "hrrr weather, terrain wind (120 m mesh)" in md
    assert "era5 weather, uniform wind, nearest ignition, untuned" in diagnose.markdown(
        "fit", {}, 3
    )
    assert "region ignition" in diagnose.markdown("fit", {}, 3, {"ignition": "region"})
    with pytest.raises(SystemExit, match="--wind-mesh"):
        diagnose.main(["--wind-mesh", "60"])


@pytest.mark.network
def test_hrrr_live(tmp_path):
    data = weather.fetch_json(*POINT, model="hrrr", cache_dir=tmp_path)
    wx = weather.HourlyWeather.from_open_meteo(data, "hrrr")
    assert len(wx.times) == 24 and np.isfinite(wx.wind_speed_10m).all()
    assert weather.cache_path(*POINT, "hrrr", cache_dir=tmp_path).exists()
