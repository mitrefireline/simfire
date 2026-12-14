"""Generate WindNinja reference outputs for the terrain wind parity test.

Writes ``crates/simfire-core/tests/data/windninja/<case>.txt``: the DEM the case ran on and
WindNinja's 20-ft wind (u, v in m/s) at every cell. ``tests/windninja_parity.rs`` compares
``simfire_core::wind`` against them. The files are generated: never edit them by hand.

Each case is a DEM, a domain-average wind and a latitude. WindNinja runs its
mass-conserving solver (``initialization_method domainAverageInitialization``, no diurnal or
stability terms) with the mesh resolution equal to the DEM cell size, so its mesh nodes sit
on the DEM cells and the two solvers see the same terrain. Vegetation is grass and both
heights are 20 ft unless a case sets ``vegetation``, ``input_height`` or ``output_height``
(meters; the case file records all three). The ``*_mesh120`` cases use a 120 m mesh on the
30 m DEM (replay's default ``--wind-mesh``); their u and v are WindNinja's output on that
mesh, with ``mesh_*`` header keys.

Values are written at full float32 precision (the DEM goes to WindNinja as float32 and its
output is float32), so the files reproduce WindNinja's input and output exactly and the
parity test's residual is the solvers' own.

DEMs are written as GeoTIFFs in UTM zone 11N (EPSG:32611), centered on the zone's central
meridian at the case's latitude, so grid north is true north at the center and WindNinja
applies no direction correction. The real cases are crops of LANDFIRE elevation (Albers
grid) relabeled into that frame: the terrain shape is real, the coordinates are not. A crop
whose LANDFIRE clip is not cached (the Chelan Hills clip comes from a ``simfire replay --set
fit`` run) is read back from its existing case file, so every case regenerates from the repo.

Usage (Docker image built from ``Dockerfile`` here; see README.md)::

    uv run python tools/windninja_oracle/make_cases.py [--image simfire-windninja-oracle:121ca01]
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "crates/simfire-core/tests/data/windninja"
IMAGE = "simfire-windninja-oracle:121ca01"
WINDNINJA_COMMIT = "121ca014f713a5001cc5bcba53f15ac1ae78cc88"
CELL = 30.0
#: 20 ft, the fire-behavior reference height, in meters.
HEIGHT_20FT = 6.096


def gaussian_hill(nx: int = 64, ny: int = 64) -> np.ndarray:
    x = (np.arange(nx) - (nx - 1) / 2) * CELL
    y = (np.arange(ny) - (ny - 1) / 2) * CELL
    xx, yy = np.meshgrid(x, y)
    return 1000.0 + 200.0 * np.exp(-(xx**2 + yy**2) / (2 * 250.0**2))


def ridge(nx: int = 80, ny: int = 48) -> np.ndarray:
    """A north-south ridge, 150 m high, slightly off center, with a saddle."""
    x = (np.arange(nx) - 0.45 * (nx - 1)) * CELL
    y = (np.arange(ny) - (ny - 1) / 2) * CELL
    xx, yy = np.meshgrid(x, y)
    saddle = 1.0 - 0.4 * np.exp(-(yy**2) / (2 * 200.0**2))
    return 500.0 + 150.0 * saddle * np.exp(-(xx**2) / (2 * 200.0**2))


def blocky(dem: np.ndarray, k: int) -> np.ndarray:
    """``dem`` with each ``k`` x ``k`` block (from the south-west corner) set to its mean.

    On a mesh ``k`` cells wide, WindNinja coarsens the DEM by sampling it at each mesh
    node (``Mesh::buildStandardMesh``, ``resample_Grid_in_place(..., order0)``) while
    ``simfire_core::wind`` averages each block; on a block-constant DEM the two agree
    exactly, so a case on one compares the coarse-mesh solve alone."""
    ny, nx = dem.shape
    if nx % k or ny % k:
        raise ValueError(f"{nx}x{ny} is not a multiple of {k}")
    means = dem.reshape(ny // k, k, nx // k, k).mean(axis=(1, 3))
    return np.repeat(np.repeat(means, k, axis=0), k, axis=1)


def landfire_crop(path: Path, size: int) -> np.ndarray:
    """The ``size`` x ``size`` window of the LANDFIRE elevation with the most relief (largest
    standard deviation), searched on a 16-cell lattice so the choice is deterministic."""
    from simfire.scenario import Scenario

    elev = Scenario.from_geotiff(path).landscape.elevation.astype(np.float64)
    h, w = elev.shape
    best, where = -1.0, (0, 0)
    for r in range(0, h - size + 1, 16):
        for c in range(0, w - size + 1, 16):
            s = float(elev[r : r + size, c : c + size].std())
            if s > best:
                best, where = s, (r, c)
    r, c = where
    return elev[r : r + size, c : c + size]


def float32_text(x: float) -> str:
    """The shortest decimal that reads back as the same float32."""
    return np.format_float_positional(np.float32(x), unique=True, trim="-")


def case_file_dem(name: str) -> np.ndarray:
    """The elevation grid stored in an existing case file."""
    lines = [ln for ln in (OUT / f"{name}.txt").read_text().splitlines() if ln[:1] != "#"]
    head = dict(ln.split(" ", 1) for ln in lines[: lines.index("elevation")])
    ny = int(head["ny"])
    start = lines.index("elevation") + 1
    return np.array(
        [[float(x) for x in row.split()] for row in lines[start : start + ny]], np.float64
    )


def crop(name: str, clip: Path, size: int) -> np.ndarray:
    """The LANDFIRE crop for case ``name``: from ``clip`` when it exists, else from the
    case file a previous run wrote (float32 exact, so the DEM is the same)."""
    if clip.exists():
        return landfire_crop(clip, size)
    print(f"{name}: {clip} not cached; reusing the DEM in {name}.txt")
    return case_file_dem(name)


def cases() -> list[dict]:
    cache = Path.home() / ".cache/simfire/landfire"
    post = ROOT / "tests/data/replay_post_2024/landfire.tif"
    chelan = cache / "10a8ff7fefb5238a/landfire.tif"
    return [
        dict(name="gaussian_hill", dem=gaussian_hill(), lat=37.0, speed=10.0, frm=270.0),
        dict(name="gaussian_hill_light", dem=gaussian_hill(), lat=37.0, speed=2.0, frm=0.0),
        dict(name="ridge", dem=ridge(), lat=40.0, speed=6.0, frm=240.0),
        # Post Fire 2024 (Gorman, CA): the replay fixture's LANDFIRE clip.
        dict(
            name="post_2024",
            dem=crop("post_2024", post, 96),
            lat=34.73,
            speed=8.0,
            frm=315.0,
        ),
        # Steep slopes above Lake Chelan, WA (the fit set's Chelan Hills 2026 frame).
        dict(
            name="chelan_hills",
            dem=crop("chelan_hills", chelan, 96),
            lat=47.83,
            speed=5.0,
            frm=200.0,
        ),
        # The coarse-mesh path replay uses by default (--wind-mesh 120 on 30 m cells): the
        # wind is solved on a 120 m mesh and returned on that mesh.
        dict(
            name="gaussian_hill_mesh120",
            dem=blocky(gaussian_hill(), 4),
            lat=37.0,
            speed=10.0,
            frm=270.0,
            mesh=120.0,
        ),
        dict(
            name="post_2024_mesh120",
            dem=crop("post_2024_mesh120", post, 96),
            lat=34.73,
            speed=8.0,
            frm=315.0,
            mesh=120.0,
        ),
        # Steeper real terrain on the coarse mesh.
        dict(
            name="chelan_hills_mesh120",
            dem=crop("chelan_hills_mesh120", chelan, 96),
            lat=47.83,
            speed=5.0,
            frm=200.0,
            mesh=120.0,
        ),
        # Rougher vegetation: the roughness height and displacement enter the profile, the
        # domain top and the output height.
        dict(name="ridge_brush", dem=ridge(), lat=40.0, speed=6.0, frm=240.0, veg="brush"),
        # Trees, with a 10 m input wind and a 20-ft output: input and output heights differ.
        dict(
            name="gaussian_hill_trees_10m",
            dem=gaussian_hill(),
            lat=37.0,
            speed=8.0,
            frm=300.0,
            veg="trees",
            input_height=10.0,
        ),
        # A light 10 m wind far north: the boundary layer (0.2 u*/f) sits inside the domain,
        # so the latitude and the input height's part in u* move the field.
        dict(
            name="ridge_light_62n",
            dem=ridge(),
            lat=62.0,
            speed=1.5,
            frm=20.0,
            input_height=10.0,
        ),
        # A 10 m output under a 20-ft input, on grass.
        dict(
            name="ridge_output_10m",
            dem=ridge(),
            lat=40.0,
            speed=6.0,
            frm=240.0,
            output_height=10.0,
        ),
    ]


def vegetation(case: dict) -> str:
    return case.get("veg", "grass")


def input_height(case: dict) -> float:
    return case.get("input_height", HEIGHT_20FT)


def output_height(case: dict) -> float:
    return case.get("output_height", HEIGHT_20FT)


def write_dem(path: Path, dem: np.ndarray, lat: float) -> None:
    import rasterio
    from rasterio.transform import from_origin
    from rasterio.warp import transform

    xs, ys = transform("EPSG:4326", "EPSG:32611", [-117.0], [lat])
    ny, nx = dem.shape
    west = xs[0] - nx * CELL / 2
    north = ys[0] + ny * CELL / 2
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=nx,
        height=ny,
        count=1,
        dtype="float32",
        crs="EPSG:32611",
        transform=from_origin(west, north, CELL, CELL),
    ) as ds:
        ds.write(dem.astype(np.float32), 1)


def run_windninja(image: str, work: Path, case: dict) -> tuple[np.ndarray, np.ndarray]:
    write_dem(work / "dem.tif", case["dem"], case["lat"])
    cmd = [
        "docker", "run", "--rm", "-v", f"{work}:/work", image,
        "--num_threads", "1",
        "--elevation_file", "/work/dem.tif",
        "--initialization_method", "domainAverageInitialization",
        "--input_speed", f"{case['speed']}", "--input_speed_units", "mps",
        "--input_direction", f"{case['frm']}",
        "--input_wind_height", f"{input_height(case)!r}", "--units_input_wind_height", "m",
        "--output_wind_height", f"{output_height(case)!r}", "--units_output_wind_height", "m",
        "--vegetation", vegetation(case),
        "--mesh_resolution", f"{mesh_resolution(case)}", "--units_mesh_resolution", "m",
        "--output_speed_units", "mps",
        "--diurnal_winds", "false",
        "--write_huvw_output", "true",
        "--output_path", "/work/out",
    ]  # fmt: skip
    (work / "out").mkdir(exist_ok=True)
    subprocess.run(cmd, check=True, capture_output=True, text=True)
    tifs = sorted((work / "out").glob("*_huvw.tif"))
    if len(tifs) != 1:
        raise RuntimeError(f"expected one HUVW output, found {tifs}")
    import rasterio

    with rasterio.open(tifs[0]) as ds:
        desc = [d or "" for d in ds.descriptions]
        bands = {d.split()[0].lower() if d else str(i): i + 1 for i, d in enumerate(desc)}
        # Bands are H, U, V, W (then speed and direction); fall back to positions.
        u = ds.read(bands.get("u", 2)).astype(np.float64)
        v = ds.read(bands.get("v", 3)).astype(np.float64)
        if u.shape != mesh_shape(case):
            raise RuntimeError(f"output {u.shape} != mesh {mesh_shape(case)}")
    return u, v


def mesh_resolution(case: dict) -> float:
    return case.get("mesh", CELL)


def mesh_shape(case: dict) -> tuple[int, int]:
    """(rows, cols) of WindNinja's mesh and output grid: whole mesh cells from the
    south-west corner (``AsciiGrid::resample_Grid_in_place``)."""
    ny, nx = case["dem"].shape
    res = mesh_resolution(case)
    return int(ny * CELL / res), int(nx * CELL / res)


def write_case(case: dict, u: np.ndarray, v: np.ndarray) -> Path:
    ny, nx = case["dem"].shape
    res = mesh_resolution(case)
    coarse = res != CELL
    lines = [
        f"# WindNinja reference '{case['name']}', generated by tools/windninja_oracle/"
        "make_cases.py: do not edit.",
        f"# WindNinja commit {WINDNINJA_COMMIT}, mass-conserving solver, domain-average "
        f"initialization, vegetation {vegetation(case)}, "
        + (f"mesh resolution {res:g} m." if coarse else "mesh resolution = cell size."),
        "# Grids are row-major, row 0 north, float32 values. u is eastward, v northward (m/s)"
        " at the output height"
        + (", on WindNinja's mesh_nx x mesh_ny output grid." if coarse else "."),
        f"nx {nx}",
        f"ny {ny}",
        f"cell_size {CELL:g}",
        f"latitude {case['lat']:g}",
        f"speed {case['speed']:g}",
        f"from {case['frm']:g}",
        f"vegetation {vegetation(case)}",
        f"input_height {input_height(case)!r}",
        f"output_height {output_height(case)!r}",
    ]
    if coarse:
        mesh_ny, mesh_nx = mesh_shape(case)
        lines += [f"mesh_resolution {res:g}", f"mesh_nx {mesh_nx}", f"mesh_ny {mesh_ny}"]
    for label, grid in (("elevation", case["dem"]), ("u", u), ("v", v)):
        lines.append(label)
        lines.extend(" ".join(float32_text(x) for x in row) for row in grid)
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{case['name']}.txt"
    path.write_text("\n".join(lines) + "\n")
    return path


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--image", default=IMAGE)
    ap.add_argument("--only", help="comma-separated case names")
    args = ap.parse_args()
    if not shutil.which("docker"):
        raise SystemExit("docker not found")
    only = set(args.only.split(",")) if args.only else None
    for case in cases():
        if only and case["name"] not in only:
            continue
        with tempfile.TemporaryDirectory(prefix="wn-") as tmp:
            u, v = run_windninja(args.image, Path(tmp), case)
        path = write_case(case, u, v)
        spd = np.hypot(u, v)
        print(
            f"{case['name']}: {u.shape[1]}x{u.shape[0]}, speed {spd.min():.2f}-"
            f"{spd.max():.2f} m/s -> {path.relative_to(ROOT)}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
