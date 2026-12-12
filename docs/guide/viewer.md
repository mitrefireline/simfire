# Browser viewer

_Part of the [SimFire v3 docs](../../README.md#documentation)._

![The viewer in 3D terrain mode](../media/viewer-3d.jpg)

**Try it online:** the viewer is hosted at <https://cameronhilton.github.io/simfire/>, with the
scenario gallery below, and these docs are at <https://cameronhilton.github.io/simfire/docs/>
(the header's "Docs" link). GitHub Pages builds both from the `v3` branch
(`.github/workflows/pages.yml`); `tools/build_site.sh` builds the same site locally into `_site/`.

The viewer runs the same engine compiled to WebAssembly (about 220 KB, no dependencies) in a static page.
To run it yourself:

```bash
tools/build_web.sh                                   # needs: rustup target add wasm32-unknown-unknown
uv run simfire export-web --scenario scenarios/julian --ignite-lonlat=-116.585,33.095
python3 -m http.server -d web 8765                   # open http://localhost:8765
```

The export is optional for a first look: the [scenario gallery](#scenario-gallery) ships Julian, the
Post Fire and two more replays with the page.

Click to ignite, drag to cut dozer or hand lines, lay wet lines or drop retardant, steer the
wind with the compass, and use Snapshot/Restore to try a different plan from the same moment. Tick "Compare" to run
the snapshot forward without your later actions alongside yours: cells your lines saved show green,
cells that burned only because of your actions show magenta.
The compass and the direction slider set the wind direction relative to the map grid's north. On LANDFIRE bundles that is
within a fraction of a degree of true north; `simfire run --wind-from` takes true north and rotates it.
The Map panel switches the base layer (fuel, elevation, slope, canopy, live spread rate, fuel
moisture) and draws arrival-time contours over the burned area.
"3D terrain" (or `t`) drapes the live map over a WebGL2 terrain mesh you can orbit, with 1–3× vertical exaggeration; click to ignite there, and draw lines in 2D.
In 3D a compass turns with the camera (true north from the bundle's corners, "grid N" on procedural
landscapes), and "Reset view" (or `0`, `Home`) returns to the starting view from the south.
Procedural landscapes work without any exported data.
The "View time" slider shows the map at any earlier time from the arrival times, without
rerunning; drag it back to the right end, or press Play, to return to now. "Copy link" puts
the run in the URL (`#run=...`: the scenario, the controls at reset, and every ignition, line
and weather change with its time), and opening the link replays it to the same state. The
URL fragment also picks a scenario (`#julian`, `#proc:7`), including when it changes in an open
page. "GeoJSON" downloads the burned area at the time shown as polygons in lon/lat, for a
scenario exported with a georeference. The map has a scale bar and a north arrow (grid north
on procedural landscapes). If `web/simfire.wasm` was built from older engine code than the
page expects, the page says to rerun `tools/build_web.sh`.
A footer line and the "About" panel credit the original MITRE SimFire and its authors, the
`behave` physics and the data sources (LANDFIRE, NIFC WFIGS, Open-Meteo), state that this
fork is not affiliated with MITRE, and say that the viewer is a research and education tool,
not an operational forecast, with no historical suppression in replays.

A historical fire can be replayed in the viewer next to its mapped perimeters (see
[Historical replay](replay.md)):

```bash
uv run simfire export-web --replay tests/data/replay_post_2024   # the checked-in Post Fire data
uv run simfire export-web --replay Post --year 2024 --state CA   # or fetch a fire (network)
python3 -m http.server -d web 8765                   # open http://localhost:8765/#post-2024
```

`--replay` takes a fire directory (`fire.json`, plus optional `landfire.tif` and `weather.json`
as in `tests/data/replay_post_2024`), a saved fire JSON, or a WFIGS incident name or IRWIN ID,
and accepts `simfire replay`'s `--start`, `--moisture`, `--spinup-hours` and `--seed`. The
export runs the replay once and adds a `replay` block (`simfire-replay/2`) to the scenario: the
perimeters (outlines in cell coordinates and rasterized masks in `<name>.replay.bin`), the hourly
weather schedule, the ignition cell and time, the offline scores, and the dead fuel moisture
conditioned on the 10 days of weather before ignition (`<name>.spinup.bin`, float32, 12 bytes
per cell: +2.6 MB for the Post Fire; the gallery's palette encoding is smaller). Plain scenarios are unchanged. In Replay mode the viewer
loads that moisture and ignites at once (about 0.3 s from opening the page to the ignited
Post Fire in headless Chromium, against about 41 s when the browser had to spin up the fuels
itself), where and when `simfire replay` does, and drives the weather, rain included, from the
schedule (the weather controls show the current hour and are locked). The conditioned fuels
don't depend on the fire options (spotting, crown fire, acceleration, seed), so changing them
needs no new spin-up. A bundle exported before the spin-up was saved (`simfire-replay/1`)
still works: the viewer spins up in the page once and keeps the result in the browser's
IndexedDB, keyed by the bundle's contents and the engine build, so later loads skip it.
The in-page spin-up matches the exported one to float32 rounding (the WebAssembly build uses
Rust's own `exp`/`sin`/`cos`), and both reproduce the offline Dice on the Post Fire. The newest perimeter at or before the simulation time is
outlined in cyan, with cells it holds that the simulation hasn't burned shaded blue (missed)
and simulated burned cells outside it shaded violet (false alarm); the 3D view shows the same.
The header shows the UTC date and time. The run stops at each perimeter time to score it:
the table lists observed and simulated hectares, Sørensen-Dice, and the Dice `simfire replay`
got at export ("Ref"). With the default settings they match exactly. "Next perimeter" (`n`)
runs to the next one, a row click runs or rewinds to that one, and lines, snapshots and the
no-action compare work as usual.

## Scenario gallery

The scenario picker lists a small gallery of real landscapes that are checked into
`web/gallery/`, so they open with no export step and no data download. Local exports from
`simfire export-web` (`web/scenarios/`, untracked) and the procedural maps are listed
alongside them.

| Bundle | Grid (30 m) | What | gzip size |
|---|---|---|---|
| `julian` | 561 × 518 | The README quick-start landscape near Julian, CA (LANDFIRE LF2025), with its suggested ignition | 0.71 MB |
| `post-2024` | 513 × 600 | Post Fire replay (2024, I-5 near Gorman, CA), cropped from the held-out set's 513 × 1113 frame | 1.59 MB |
| `thompson-2024` | 440 × 388 | Thompson Fire replay (2024, Oroville, CA), calibration (fit) set, its full frame | 0.95 MB |
| `apple-acres-2025` | 340 × 396 | Apple Acres Fire replay (2025, north-central WA), calibration (fit) set, its full frame | 0.79 MB |

The four bundles total 4.04 MB (`web/gallery/index.json` lists each file's size). The
replays are `simfire replay` runs (seed 0, default options, perimeters scored to 120 h) with
the precomputed fuel spin-up, so they ignite at once, and their Dice equals the stored Ref.
Each bundle's `about` line, shown above the panels, names the place or fire and its data
sources (LANDFIRE fuels and terrain, NIFC WFIGS perimeters, Open-Meteo weather). Fires come
from the calibration set (`simfire.data.fire_set.FIT`). The Post Fire is the only held-out
fire allowed (it is already shown in the README), and a test enforces that. A frame larger
than 600 cells a side is cropped at 30 m to a window centred on the perimeters scored
within 120 h. That is why the Post bundle's scores differ from the held-out table, which
uses the full frame. Thompson and Apple Acres use their set frames unchanged, so their Ref
equals a seed-0 `simfire replay --set fit` run.

`#julian` and `#post-2024` open a gallery bundle unless a local export has the same name,
which wins. `#gallery:post-2024` always opens the gallery copy. Run links record which one
was used.

Each file is gzip-compressed (`<file>.gz`). The viewer inflates the files with the browser's
`DecompressionStream`, or takes them as they are if the server already decoded them
(`Content-Encoding: gzip`). A browser without `DecompressionStream` shows an error for
gallery bundles only. To keep the replays small, their spin-up file uses a lossless
palette encoding (`"encoding": "float32-palette"`, see `simfire.replay.encode_spinup`).
Cells share few distinct moisture triples, so the file holds the distinct triples plus a
per-cell index, which halves the compressed size or better (Post: 2.65 MB to 1.01 MB). Plain exports keep
`float32-le`. The viewer reads both.

The bundles are generated files. Edit the manifest (`GALLERY` in
`python/simfire/gallery.py`) and regenerate, never edit the files by hand:

```bash
uv run python tools/build_gallery.py                               # prints each bundle's size
HTTPS_PROXY=http://127.0.0.1:9 uv run python tools/build_gallery.py   # proves it reads only the cache
```

It reads only `~/.cache/simfire` (LANDFIRE clips, WFIGS records, Open-Meteo weather) once
each fire has been fetched. `simfire replay --set fit` fills it for the fit-set fires,
`simfire replay --set holdout --only post-2024` for Post, and the README quick start's
`simfire fetch --bbox ... --name julian` for Julian. The output is
byte-for-byte the same on a rerun (gzip with no name and mtime 0; `tests/test_gallery.py`
checks this on a small offline input), so an unchanged gallery leaves git clean. Keep the
total near 4 MB: each bundle is at most 600 cells a side, and a replay costs about 5 to
6 bytes per cell compressed.
