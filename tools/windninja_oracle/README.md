# WindNinja oracle

Generates `crates/simfire-core/tests/data/windninja/*.txt`: 20-ft winds from USFS
[WindNinja](https://github.com/firelab/windninja) (Missoula Fire Sciences Laboratory; public
domain, outside contributions BSD-3-Clause) for the terrain wind parity test
(`crates/simfire-core/tests/windninja_parity.rs`). The files are generated: never edit them.

Each case is a DEM and a domain-average wind, run through WindNinja's mass-conserving solver
(domain-average initialization, vegetation grass, no diurnal or stability terms, 20-ft input
and output heights, mesh resolution equal to the cell size unless stated). `make_cases.py`
lists them:

| Case | DEM | Wind |
|---|---|---|
| `gaussian_hill` | 64 x 64 at 30 m, 200 m Gaussian hill (σ 250 m) | 10 m/s from 270°, 37° N |
| `gaussian_hill_light` | same | 2 m/s from 0° (boundary layer below the domain top in places) |
| `ridge` | 80 x 48 at 30 m, 150 m north-south ridge with a saddle | 6 m/s from 240°, 40° N |
| `post_2024` | 96 x 96 crop of the Post Fire LANDFIRE clip (`tests/data/replay_post_2024`), most relief | 8 m/s from 315°, 34.73° N |
| `chelan_hills` | 96 x 96 crop of the fit set's Chelan Hills 2026 clip (cached LANDFIRE), most relief | 5 m/s from 200°, 47.83° N |
| `gaussian_hill_mesh120` | the Gaussian hill made of 4 x 4 constant blocks, **120 m mesh** | 10 m/s from 270°, 37° N |
| `post_2024_mesh120` | the `post_2024` crop, **120 m mesh** | 8 m/s from 315°, 34.73° N |

The two `*_mesh120` cases run the coarse mesh replay uses by default (`--wind-mesh 120`).
WindNinja then writes its output on the 120 m mesh, so their `u` and `v` grids are
`mesh_nx` x `mesh_ny` (header keys `mesh_resolution`, `mesh_nx`, `mesh_ny`). WindNinja
coarsens the DEM by sampling one cell per mesh block, while `simfire_core::wind` averages the
block; on the block-constant hill the two agree, and the parity test explains how it
handles the real crop.

DEMs are written in UTM zone 11N at the zone's central meridian, so WindNinja applies no
grid-to-true-north correction; the real crops keep their elevations but not their
coordinates.

## Running it

WindNinja is built from source in Docker (no official image). The image is about 2.6 GB:
Ubuntu 24.04, GDAL, NetCDF, Boost and WindNinja's command-line build without the GUI or the
OpenFOAM momentum solver. The commit is pinned in the `Dockerfile`
(`121ca014f713a5001cc5bcba53f15ac1ae78cc88`, 2026-11-30).

```bash
docker build -t simfire-windninja-oracle:121ca01 tools/windninja_oracle
uv run python tools/windninja_oracle/make_cases.py            # all cases
uv run python tools/windninja_oracle/make_cases.py --only ridge
```

The script writes each DEM to a temporary directory, runs `WindNinja_cli` in the container
with that directory mounted, reads the HUVW GeoTIFF output (float32 u, v at 20 ft) and writes
the case file. The real cases read LANDFIRE clips from `~/.cache/simfire/landfire` (the
Chelan Hills clip is there after a `simfire replay --set fit` run).

To remove the oracle afterwards:

```bash
docker rmi simfire-windninja-oracle:121ca01
docker builder prune      # build cache from the image build
```

## Case file format

Comment lines start with `#`. Then `key value` lines (`nx`, `ny`, `cell_size` in m,
`latitude`, `speed` in m/s, `from` in degrees, `height` in m), then three grids, each a label
line (`elevation`, `u`, `v`) followed by `ny` rows of `nx` space-separated values, row 0
north. `u` is eastward and `v` northward wind (m/s) at the output height.
