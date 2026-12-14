"""Replay skill with uniform wind against terrain-downscaled wind (N3), per fire.

Runs every scored fire of the fit and held-out sets twice with the same ember seeds: once
with each hour's wind uniform (the default) and once with ``wind_model="terrain"``. Nothing
is fitted: the solver's settings are WindNinja's defaults and the mesh spacing is the
:class:`simfire.replay.ReplayConfig` default, fixed before any run. Scores are those of
:mod:`simfire.calibrate` (growth-phase and all-perimeter Dice, area ratios).

It reads fires, LANDFIRE clips and weather from the cache; a fire whose data isn't cached
would be downloaded, so run it offline (e.g. ``HTTPS_PROXY=http://127.0.0.1:9``) to make a
missing file fail instead::

    uv run python tools/terrain_wind_eval.py --seeds 3 --json out/terrain_wind_eval.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from simfire import calibrate
from simfire.data import fire_set

UNIFORM: dict = {}
TERRAIN = {"wind_model": "terrain"}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--sets", default="fit,holdout", help="comma-separated fire sets")
    ap.add_argument("--only", help="comma-separated fire keys (default: every scored fire)")
    ap.add_argument("--seeds", type=int, default=3, help="ember seeds per replay")
    ap.add_argument("--workers", type=int, default=min(3, os.cpu_count() or 1))
    ap.add_argument("--json", help="write every score here")
    args = ap.parse_args()
    report = {"seeds": args.seeds, "sets": {}}
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for set_name in args.sets.split(","):
            keys = [f.key for f in fire_set.get(set_name) if f.scored]
            if args.only:
                keys = [k for k in keys if k in args.only.split(",")]
            if not keys:
                continue
            print(f"{set_name}: {', '.join(keys)}", file=sys.stderr, flush=True)
            ev = calibrate.Evaluator(set_name, keys, args.seeds, pool)
            uniform, terrain = ev(UNIFORM), ev(TERRAIN)
            report["sets"][set_name] = {"uniform": uniform, "terrain": terrain}
            title = f"{set_name} set, {args.seeds} seeds (uniform wind -> terrain wind)"
            print(calibrate._table(title, uniform, terrain).replace("untuned -> fitted", ""))
            print(
                calibrate._per_perimeter(set_name, uniform, terrain).replace(
                    "untuned -> fitted", "uniform -> terrain"
                )
            )
    print(f"done in {time.perf_counter() - t0:.0f} s", file=sys.stderr)
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
