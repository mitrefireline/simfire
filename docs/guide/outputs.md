# GIS outputs and burn probability

_Part of the [SimFire v3 docs](../../README.md#documentation)._

## GIS outputs

`--out-dir` writes a run's results for GIS tools, next to the usual image:

```bash
uv run simfire run --scenario scenarios/julian --ignite-lonlat=-116.585,33.095 \
    --wind-mph 25 --wind-from 45 --hours 8 --out julian.png \
    --out-dir out/julian --perimeter-interval 60
```

- GeoTIFFs on the scenario's own grid, CRS and transform: `arrival_time.tif` (minutes),
  `flame_length.tif` (m) and `fireline_intensity.tif` (kW/m) at ignition, `spread_rate.tif`
  (head fire m/min under the conditions at the end of the run, as FlamMap reports it, not the
  rate when the cell ignited), `crown_state.tif` (0 surface, 1 torching, 2 crowning) and
  `burn_state.tif` (1 burning, 2 burned out). Unburned cells are nodata.
- `perimeters.geojson`: the burned area in WGS84 every `--perimeter-interval` minutes and at
  the end, one MultiPolygon per time with `time_min`, `time_h`, `cells` and `area_ha`.
  Unburned islands are holes and spot fires are separate polygons.
- `outputs.json`: a manifest of the files, units and nodata values.

Procedural landscapes have no CRS. Their rasters are written on a local grid in meters with
no CRS, and their perimeters are skipped (GeoJSON is WGS84 only). From Python:
`simfire.outputs.write_outputs(sim, scn, "out/julian", perimeter_interval=60)`.

## Burn probability

`--ensemble N` runs the same ignition N times with perturbed inputs (FSPro-style) and writes
the results into `--out-dir` instead of an image:

```bash
uv run simfire run --scenario scenarios/julian --ignite-lonlat=-116.585,33.095 \
    --wind-mph 25 --wind-from 45 --hours 8 --ensemble 50 --out-dir out/julian-ens
```

Each member draws its own inputs: the wind speed times a lognormal factor with median 1
(`--wind-speed-sigma`, log-sd 0.2, about ±20 %), the wind direction plus a normal turn
(`--wind-from-sd`, 15°), and the 1-, 10- and 100-h dead fuel moistures times one lognormal
factor (`--moisture-sigma`, log-sd 0.15; live moisture is unchanged). Member k uses ember
seed `--seed` + k (`--same-ember-seed` turns that off). **These spreads are stated
assumptions, not fitted to forecast or observed error, so the output is an uncalibrated
spread of inputs, not a forecast probability.** Runs are reproducible from the scenario,
inputs, `--seed` and N, and a larger N with the same seed adds members without changing the
first ones.

Memory: members run one at a time, but every member's arrival times are kept, about
4 × N × rows × cols bytes (float32), and twice that while the percentiles are computed. A
1000 × 1000 scenario with N = 100 needs about 400 MB, peaking near 800 MB.

- `burn_probability.tif`: the share of members that burned each cell (0 to 1), and
  `burn_probability.png`, a preview over the landscape.
- `arrival_p10.tif`, `arrival_p50.tif`, `arrival_p90.tif`: the time (minutes) by which 10,
  50 or 90 % of members had burned each cell. A member that never burned the cell counts
  as never arriving, so a percentile is nodata where fewer than that share burned it.
- `arrival_p50.geojson`, `arrival_p90.geojson`: the area at least half (90 %) of members
  had burned by each `--perimeter-interval` and at the end. The last one is the 0.5 (0.9)
  burn-probability contour.
- `ensemble.json`: the settings and every member's drawn inputs.

From Python: `simfire.ensemble.run_ensemble(scn, (x, y), n=50, minutes=480, seed=0,
wind_speed=..., wind_from=..., moisture=...)`, then `simfire.ensemble.write_ensemble(result,
scn, "out/julian-ens")`.
