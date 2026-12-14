#!/usr/bin/env python3
"""Regenerate the viewer's scenario gallery (`web/gallery/`) from cached data.

    uv run python tools/build_gallery.py              # every bundle in simfire.gallery.GALLERY
    HTTPS_PROXY=http://127.0.0.1:9 uv run python tools/build_gallery.py   # prove it's offline

Reads only `~/.cache/simfire` (LANDFIRE clips, WFIGS fire records, Open-Meteo weather) once
each fire has been fetched; a missing cache entry needs the network once (and the LANDFIRE
email, see the README). The bundles are generated files: change `python/simfire/gallery.py`
and rerun this, never edit them by hand. Prints each bundle's compressed size and the total.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main(argv: list[str] | None = None) -> int:
    from simfire import gallery

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=str(ROOT / gallery.WEB_GALLERY), help="gallery directory")
    ap.add_argument("--quiet", action="store_true", help="don't print progress")
    args = ap.parse_args(argv)

    def say(msg: str) -> None:
        if not args.quiet:
            print(msg, file=sys.stderr)

    index = gallery.build(args.out, progress=say)
    cols = ("json", 9), ("bin", 10), ("replay", 8), ("spinup", 10), ("total", 10)
    print(f"{'bundle':<20} {'grid':>9} " + " ".join(f"{c:>{w}}" for c, w in cols))
    for e in index:
        f = e["files"]
        n = e["name"]
        print(
            f"{n:<20} {e['width']:>4}x{e['height']:<4} {f[f'{n}.json.gz']:>9,} "
            f"{f[f'{n}.bin.gz']:>10,} {f.get(f'{n}.replay.bin.gz', 0):>8,} "
            f"{f.get(f'{n}.spinup.bin.gz', 0):>10,} {e['bytes']:>10,}"
        )
    total = sum(e["bytes"] for e in index)
    print(f"total {total:,} bytes ({total / 2**20:.2f} MiB) in {len(index)} bundles -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
