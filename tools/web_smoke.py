"""Headless smoke test of the browser viewer (`web/`): an opt-in gate step.

Builds `web/simfire.wasm` (tools/build_web.sh), exports two scenarios into a temporary copy
of `web/` (a procedural landscape with a suggested ignition, and the checked-in Post Fire
replay fixture, offline), serves it on a free local port and drives it in headless Chromium:

* the page loads and the engine starts;
* the sim runs: Play advances the clock and the fire burns area;
* a scenario switch racing a bundle fetch ends on the newest pick, and the render loop
  survives Reset during a load;
* a missing bundle shows an HTTP error the viewer recovers from;
* scenario names are URL-encoded in fetches (N12);
* viewer basics (N17): the scale bar and north arrow show; the time scrubber draws a past
  time and returns to live; a run link (ignition, line, weather change, snapshot/restore)
  opened in a new page rebuilds the same run, in plain and replay mode, and input during
  the rebuild (Play, a click, the wind slider) doesn't change it; hostile links
  (half-cell, string or huge line points, an unknown tool or control, a huge run time, a
  cell off the grid, an oversize payload, a decompression bomb) show an error instead of
  hanging, and the page stays usable; a hashchange
  switches scenario; the burned area downloads as GeoJSON polygons; a stale or mismatched
  `simfire.wasm` (ABI version) shows the rebuild message;
* replay spin-up (N19): a `simfire-replay/2` bundle ignites from its precomputed fuel
  moisture with no spin-up; a `simfire-replay/1` copy of it spins up in the page (drawing
  the landscape meanwhile), to the same state bit for bit, and a second load of it in the
  same browser takes the state from IndexedDB; both reproduce `simfire replay`'s Dice
  ("Ref") exactly; the replay description names the ignition rule the bundle used
  ("nearest", or "region"; "nearest" for a bundle that predates the field; a neutral text
  for an unknown one, including Object.prototype names such as "constructor");
* attribution (N19): the footer credits MITRE SimFire and the data sources and says the
  fork is not affiliated with MITRE; the About panel opens with the MITRE credits, release
  case number, data licenses and the not-a-forecast disclaimer, and closes; its weather
  credit follows the loaded scenario's weather model (ERA5, HRRR, or both without a
  replay), and a bundle that predates the model field gets ERA5's;
* 3D view (N19): a compass turns with the camera (grid north on a procedural map, true
  north on a georeferenced one), and Reset view (button, `0`) restores the starting
  camera; the 2D view keeps its own north arrow;
* scenario gallery (N18): every bundle in `web/gallery/index.json` is listed and loads from
  its gzip files (replays ignite from the palette-encoded spin-up, no spin-up run) with its
  `about` line shown and, for a replay, its recorded ERA5 weather model and credit; the
  smallest replay's Dice equals its stored Ref exactly; `#julian`
  opens the gallery's Julian, `#post-2024` the local export of that name and
  `#gallery:post-2024` the gallery's;
* nothing logs a console error or throws, apart from the 404s the test asks for, and no
  request leaves the local server (no CDN, web font or analytics);
* with --site, the assembled GitHub Pages site (tools/build_site.sh's `_site/`) served under
  a subpath (`/simfire/`, as Pages serves it): all of the above, plus the viewer's Docs link
  opens the docs, every same-site link on the docs home resolves, two of its guide links
  open their pages, a nested docs page's banner leads back to the viewer, and (under
  /simfire/) the 404 page Pages serves is styled and links to the viewer.

Needs Python Playwright with Chromium. It is not a project dependency; run it with uv:

    uv run --no-sync --with playwright python tools/web_smoke.py      # exits 0 on PASS
    uv run --no-sync --with playwright playwright install --only-shell chromium  # once, ~210 MB
    tools/check.sh --web                                              # the gate plus this

Options: --no-build (use the existing web/simfire.wasm), --url URL (test a running server
instead; it must serve the scenarios named below), --site DIR [--base PATH] (test an assembled
site, under /PATH/, default simfire), --timeout-scale X (slow machines), --headed.
"""

from __future__ import annotations

import argparse
import base64
import functools
import http.server
import json
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "web"
FIXTURE = ROOT / "tests" / "data" / "replay_post_2024"
PROC = "smoke-procedural"  # exported procedural bundle with an ignition
REPLAY = "post-2024"  # the replay fixture, exported with its precomputed spin-up
LEGACY = "post-2024-v1"  # the same as a simfire-replay/1 bundle: the viewer spins up
HRRR = "post-2024-hrrr"  # the replay bundle relabelled: HRRR weather, region ignition rule
ODD_RULE = "post-2024-odd"  # relabelled with a weather model and ignition rule the viewer lacks
NEAREST_TEXT = "at the nearest burnable cell that can spread (●)"
REGION_TEXT = "at the region rule's cell"
UNKNOWN_TEXT = "at the bundle's ignition cell (●)"
ERA5_CREDIT = "from Copernicus ERA5 and ECMWF IFS"
HRRR_CREDIT = "High-Resolution Rapid Refresh (HRRR"
MISSING = "does-not-exist"
ODD_NAME = "a b#c?d"  # never exported: only checks how the viewer builds its URLs
# --timeout-scale: stretches the wait for a replay spin-up on slower machines (CI runners).
TIMEOUT_SCALE = 1.0


def export_scenarios(out: Path) -> None:
    from simfire import Scenario
    from simfire.cli import main as cli
    from simfire.data.weather import MODELS

    scn = Scenario.procedural(96, 96, seed=3)
    scn.name = PROC
    scn.export_web(out, ignition=(48, 48))
    # The replay fixture has its own landscape and weather, so this needs no network.
    rc = cli(["export-web", "--replay", str(FIXTURE), "--max-hours", "24", "--out", str(out)])
    if rc != 0:
        raise SystemExit(f"export-web --replay failed ({rc})")
    # A copy as the first replay format wrote it: no spinup section, and no weather model or
    # ignition rule (recorded since; the viewer assumes ERA5 and "nearest" without them).
    meta = json.loads((out / f"{REPLAY}.json").read_text())
    if meta["replay"]["weather"]["source"].get("model") != "era5":
        raise SystemExit(f"{REPLAY}: export-web --replay didn't record the ERA5 weather model")
    hrrr = json.loads(json.dumps(meta))
    odd = json.loads(json.dumps(meta))
    del meta["replay"]["spinup"]
    del meta["replay"]["config"]["weather_model"]
    del meta["replay"]["config"]["ignition"]
    del meta["replay"]["weather"]["source"]["model"]
    meta["replay"]["format"] = "simfire-replay/1"
    meta["name"] = LEGACY
    (out / f"{LEGACY}.json").write_text(json.dumps(meta))
    shutil.copy(out / f"{REPLAY}.bin", out / f"{LEGACY}.bin")
    # The same bundle labelled as run on HRRR weather with the region ignition rule, for the
    # About panel's credit and the replay description only.
    hrrr["replay"]["config"]["weather_model"] = "hrrr"
    hrrr["replay"]["config"]["ignition"] = "region"
    hrrr["replay"]["weather"]["source"]["model"] = "hrrr"
    hrrr["replay"]["weather"]["source"]["provider"] = MODELS["hrrr"].provider
    hrrr["name"] = HRRR
    (out / f"{HRRR}.json").write_text(json.dumps(hrrr))
    shutil.copy(out / f"{REPLAY}.bin", out / f"{HRRR}.bin")
    # Names that are Object.prototype keys must not look up anything (both fall back).
    odd["replay"]["config"]["weather_model"] = "constructor"
    odd["replay"]["config"]["ignition"] = "constructor"
    odd["replay"]["weather"]["source"]["model"] = "constructor"
    odd["name"] = ODD_RULE
    (out / f"{ODD_RULE}.json").write_text(json.dumps(odd))
    shutil.copy(out / f"{REPLAY}.bin", out / f"{ODD_RULE}.bin")
    index = json.loads((out / "index.json").read_text())
    entry = next(e for e in index if e["name"] == REPLAY)
    index += [{**entry, "name": n} for n in (LEGACY, HRRR, ODD_RULE)]
    (out / "index.json").write_text(json.dumps(index))


class _QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *args) -> None:
        pass


def serve(directory: Path) -> tuple[http.server.ThreadingHTTPServer, str]:
    handler = functools.partial(_QuietHandler, directory=str(directory))
    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd, f"http://127.0.0.1:{httpd.server_address[1]}/"


def pick(page, value: str) -> None:
    page.evaluate(
        "v => { const s = document.querySelector('#scenario');"
        " if (![...s.options].some(o => o.value === v)) s.add(new Option(v, v));"
        " s.value = v; s.dispatchEvent(new Event('change')); }",
        value,
    )


# Minimal wasm modules standing in for a stale build: one without the version export, one
# whose sim_abi_version() returns 999.
WASM_NO_VERSION = bytes.fromhex("0061736d01000000")
WASM_VERSION_999 = bytes.fromhex(
    "0061736d01000000"  # magic, version 1
    "0105016000017f"  # types: () -> i32
    "03020100"  # functions: one of type 0
    "0713010f" + b"sim_abi_version".hex() + "0000"  # export it as sim_abi_version
    "0a0701050041e7070b"  # code: i32.const 999
)


def _fulfill(route, request=None, **kwargs) -> None:
    route.fulfill(**kwargs)


def cell_point(page, x: float, y: float) -> tuple[float, float]:
    """Client coordinates of the center of grid cell (x, y) in the 2D map."""
    return tuple(
        page.evaluate(
            """([x, y]) => {
              const r = document.querySelector('#map').getBoundingClientRect();
              const d = window.devicePixelRatio || 1, v = simfire.view;
              return [r.left + ((x + 0.5) * v.scale + v.ox) / d,
                      r.top + ((y + 0.5) * v.scale + v.oy) / d];
            }""",
            [x, y],
        )
    )


def draw_line(page, tool: str, a: tuple[int, int], b: tuple[int, int]) -> None:
    page.click(f".tools button[data-tool={tool}]")
    page.mouse.move(*cell_point(page, *a))
    page.mouse.down()
    page.mouse.move(*cell_point(page, *b), steps=12)
    page.mouse.up()
    page.click(".tools button[data-tool=ignite]")


def run_fingerprint(page) -> dict:
    """What a rebuilt run must match: time, area, spot fires and an arrival-time checksum."""
    return page.evaluate(
        """() => {
          const s = simfire.sim.stats();
          let sum = 0, n = 0;
          for (const a of simfire.sim.arrival()) if (Number.isFinite(a)) { sum += a; n++; }
          return { time: s.time, areaHa: s.areaHa, spots: s.spotFires, cells: n, sum,
                   actions: simfire.log.map(a => a[0]).join('') };
        }"""
    )


def copy_link(page) -> str:
    page.evaluate("() => history.replaceState(null, '', location.pathname)")
    page.click("#copy-link")
    page.wait_for_function("location.hash.startsWith('#run=')", timeout=10000)
    return page.evaluate("() => location.href")


def open_link(browser, link: str, watch, want: dict, name: str, timeout: int) -> dict:
    """Open `link` in a fresh page and return the rebuilt run's fingerprint."""
    other = browser.new_page()
    watch(other)
    other.goto(link)
    other.wait_for_function(
        "([n, t]) => window.simfire?.sim && simfire.meta?.name === n && !simfire.rebuilding"
        " && Math.abs(simfire.sim.time - t) < 1e-6",
        arg=[name, want["time"]],
        timeout=timeout,
    )
    fp = run_fingerprint(other)
    other.close()
    return fp


def same_run(a: dict, b: dict) -> bool:
    """Equal fingerprints, allowing float rounding in the times (the rebuild advances to
    each action's time in other steps; the engine is exact for any step size)."""
    return (
        abs(a["time"] - b["time"]) < 1e-6
        and a["areaHa"] == b["areaHa"]
        and (a["spots"], a["cells"], a["actions"]) == (b["spots"], b["cells"], b["actions"])
        and abs(a["sum"] - b["sum"]) <= 1e-9 * max(1.0, abs(a["sum"]))
    )


def run_payload(run: dict | None = None, *, deflate: bool = False, raw: bytes | None = None) -> str:
    """A `#run=` payload: the run as JSON (or `raw` bytes), plain ("j") or deflated ("z")."""
    body = raw if raw is not None else json.dumps(run).encode()
    if deflate:
        c = zlib.compressobj(9, zlib.DEFLATED, -15)
        body = c.compress(body) + c.flush()
    return ("z" if deflate else "j") + base64.urlsafe_b64encode(body).decode().rstrip("=")


def bad_links(name: str) -> dict[str, str]:
    """Hostile or broken run links, each of which must be refused with an error."""

    def run(actions=(), t=600.0, controls=None) -> dict:
        return {"v": 1, "s": f"bundle:{name}", "c": controls or {}, "a": list(actions), "t": t}

    line = lambda *xy, tool="dozer": ["l", 5, tool, 10, 10, *xy]  # noqa: E731
    return {
        "half-cell line point": run_payload(run([line(0.5, 0)])),
        "string line point": run_payload(run([line("a", 0)])),
        "huge line delta": run_payload(run([line(1e9, 0)])),
        "unknown tool": run_payload(run([line(1, 0, tool="napalm")])),
        "huge run time": run_payload(run(t=1e300)),
        "unknown control id": run_payload(run(controls={"error": "x"})),
        "ignition off the grid": run_payload(run([["i", 5, 500, 500]])),
        "oversize link": "j" + "A" * 300_000,
        "decompression bomb": run_payload(raw=b" " * 4_000_000, deflate=True),
    }


def refuses_link(browser, base: str, payload: str, watch) -> tuple[bool, str]:
    """Open a bad link in a fresh page: it must show an error, stay responsive (a hung page
    fails the in-page polling below) and end with a scenario loaded and a live loop."""
    page = browser.new_page()
    watch(page)
    try:
        page.goto(f"{base}#run={payload}")
        page.wait_for_function(
            "() => !document.querySelector('#error').hidden && window.simfire?.sim"
            " && !simfire.rebuilding",
            timeout=20000,
        )
        err = (page.text_content("#error") or "").strip()
        ok = "Could not open the shared run" in err and loop_alive(page)
        return ok, err[:90]
    except Exception as e:  # a hang shows up as a timeout
        return False, f"{type(e).__name__}: {str(e).splitlines()[0][:80]}"
    finally:
        page.close(run_before_unload=False)


def replay_dice(page) -> list[tuple[float, float]]:
    """Run the replay to its last perimeter scored at export; (viewer Dice, Ref) of each."""
    page.evaluate(
        """() => { const r = simfire.replay;
          const last = Math.max(...r.times.filter((_, i) => r.reference[i]));
          r.target = last; }"""
    )
    page.wait_for_function("simfire.replay.target === null", timeout=120000, polling=100)
    return page.evaluate(
        """() => { const r = simfire.replay;
          return r.reference.flatMap((ref, i) =>
            ref ? [[r.scores.get(i)?.dice ?? null, ref.dice]] : []); }"""
    )


def same_dice(pairs) -> bool:
    return bool(pairs) and all(d is not None and d == ref for d, ref in pairs)


def wait_replay(page, name: str, timeout: int = 120000) -> dict:
    """Wait until `name`'s replay has ignited; how it got its fuels and how long it took."""
    page.wait_for_function(
        "n => window.simfire?.sim && simfire.replay && simfire.meta?.name === n"
        " && simfire.timeOffset > 0",
        arg=name,
        timeout=int(timeout * TIMEOUT_SCALE),
        polling=50,
    )
    return page.evaluate(
        "() => ({source: simfire.spinupSource, frames: simfire.spinFrames,"
        " ms: Math.round(simfire.spinupMs)})"
    )


def weather_credit(page) -> str:
    """Which weather credit the About panel displays: "all" (ERA5 and HRRR), "era5", "hrrr"
    or "none", from the rendered text of its weather line (innerText, so hidden spans don't
    count; the dialog is opened for the read, since a closed one renders nothing)."""
    text = page.evaluate(
        """() => {
          const d = document.querySelector('#about'), was = d.open;
          if (!was) d.showModal();
          const t = document.querySelector('#weather-credit').innerText;
          if (!was) d.close();
          return t;
        }"""
    )
    text = " ".join(text.split())
    era5, hrrr = ERA5_CREDIT in text, HRRR_CREDIT in text
    return "all" if era5 and hrrr else "era5" if era5 else "hrrr" if hrrr else "none"


def compass_3d(page) -> dict:
    return page.evaluate(
        """() => ({ shown: !document.querySelector('#info3d').hidden,
          label: document.querySelector('#compass3d-label').textContent,
          angle: simfire.compass3dAngle, yaw: simfire.terrain.cam.yaw, north: simfire.north,
          transform: document.querySelector('#compass3d-arrow').style.transform,
          home: JSON.stringify(simfire.terrain.cam)
            === JSON.stringify(simfire.terrain.homeCamera()) })"""
    )


def orbit_3d(page) -> None:
    """Drag on the 3D view to turn the camera."""
    box = page.locator("#map3d").bounding_box()
    x, y = box["x"] + box["width"] / 2, box["y"] + box["height"] / 2
    page.mouse.move(x, y)
    page.mouse.down()
    page.mouse.move(x + 160, y + 20, steps=8)
    page.mouse.up()
    page.wait_for_timeout(200)


def loop_alive(page) -> bool:
    """The app's render loop clears `dirty`; a dead loop leaves it set."""
    page.evaluate("() => { simfire.dirty = true; }")
    page.wait_for_timeout(500)
    return page.evaluate("() => simfire.dirty === false")


def check_docs_site(context, url: str, check, watch, requests: list[str]) -> None:
    """The Pages site (--site): the viewer's Docs link, doc pages and links, the way back."""
    page = context.new_page()
    watch(page)
    page.on("request", lambda r: requests.append(r.url))
    page.goto(url)
    page.wait_for_function("window.simfire && window.simfire.sim", timeout=60000)
    page.locator(".site-links a", has_text="Docs").click()
    page.wait_for_load_state("load")
    check(
        "the viewer's Docs link opens the docs home",
        page.url == f"{url}docs/" and page.title().startswith("SimFire v3"),
        f"{page.url} {page.title()!r}",
    )
    # Every same-site link on the docs home (README's guide table, nav, credits) resolves.
    broken = page.evaluate(
        """async () => {
          const links = [...new Set([...document.querySelectorAll('a[href]')]
            .map(a => a.href.split('#')[0]).filter(h => h.startsWith(location.origin)))];
          const bad = [];
          for (const h of links) {
            const r = await fetch(h);
            if (!r.ok) bad.push(`${h} ${r.status}`);
          }
          return [links.length, bad];
        }"""
    )
    check("docs home: every same-site link resolves", broken[0] > 10 and not broken[1], broken)
    # Click through to two pages from the home page's guide table.
    for href, title in (("guide/viewer/", "Browser viewer"), ("validation/", "Validation")):
        page.goto(f"{url}docs/")
        page.locator(f".md-content a[href='{href}']").first.click()
        page.wait_for_load_state("load")
        h1 = page.text_content(".md-content h1") or ""
        check(f"docs link to {href}", page.url == f"{url}docs/{href}" and title in h1, page.url)
    # From a nested page, the banner leads back to the viewer.
    page.goto(f"{url}docs/guide/replay/")
    page.locator(".md-banner a", has_text="live viewer").click()
    page.wait_for_function("window.simfire && window.simfire.sim", timeout=60000)
    check("docs pages link back to the viewer", page.url == url, page.url)
    # Pages answers a missing path with the site root's 404.html: mkdocs's, whose links are
    # absolute (mkdocs.yml site_url), so it only works under /simfire/.
    if not url.endswith("/simfire/"):
        print("  note  404 page not checked: its links assume the /simfire/ subpath")
        page.close()
        return
    resp = page.goto(f"{url}404.html")
    styled = page.evaluate(
        "() => [...document.styleSheets].some(s => s.href && s.href.includes('/docs/assets/'))"
    )
    back = page.eval_on_selector(".md-banner a", "a => a.href")
    check("404 page is styled and links to the viewer", resp.ok and styled and back == url, back)
    page.close()


def run_checks(url: str, headed: bool, docs: bool = False) -> bool:
    from playwright.sync_api import sync_playwright

    checks: dict[str, bool] = {}
    console_errors: list[str] = []
    page_errors: list[str] = []
    requests: list[str] = []

    def check(name: str, ok: bool, detail: object = "") -> None:
        checks[name] = bool(ok)
        print(f"  {'ok  ' if ok else 'FAIL'}  {name}{f'  ({detail})' if detail != '' else ''}")

    def watch(pg) -> None:
        pg.on("pageerror", lambda e: page_errors.append(str(e)))
        pg.on(
            "console",
            lambda m: (
                m.type == "error"
                and console_errors.append(f"{m.text} @ {m.location.get('url', '')}")
            ),
        )

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=not headed)
        # One context for the main page and a later one that shares its IndexedDB.
        context = browser.new_context(accept_downloads=True)
        page = context.new_page()
        watch(page)
        page.on("request", lambda r: requests.append(r.url))

        page.goto(url)
        page.wait_for_function("window.simfire && window.simfire.sim", timeout=60000)
        opts = page.eval_on_selector_all("#scenario option", "os => os.map(o => o.value)")
        check("page loads with exported scenarios", f"bundle:{PROC}" in opts, len(opts))
        replay = f"bundle:{REPLAY}" if f"bundle:{REPLAY}" in opts else None
        check("replay bundles listed", replay and f"bundle:{LEGACY}" in opts)

        # Attribution: an always-visible footer line, and the About panel.
        foot = page.locator("#credits")
        foot_text = " ".join((foot.text_content() or "").split())
        check(
            "footer credits MITRE SimFire and the data, not affiliated",
            foot.is_visible()
            and (foot.bounding_box() or {}).get("height", 0) > 0
            and all(
                t in foot_text
                for t in ("MITRE SimFire", "not affiliated with MITRE", "LANDFIRE", "Open-Meteo")
            ),
            foot_text,
        )
        page.click("#about-open")
        page.wait_for_function("document.querySelector('#about').open", timeout=5000)
        about = " ".join((page.text_content("#about") or "").split())
        wanted = (
            "MITRE",
            "not affiliated with",
            "Michael Doyle",
            "Public Release Case Number 22-3261",
            "Apache",
            "behave",
            "LANDFIRE",
            "WFIGS",
            "Open-Meteo.com",
            "CC BY 4.0",
            "Copernicus ERA5",
            "High-Resolution Rapid Refresh (HRRR)",
            "not an operational fire forecast",
            "Replays model no historical suppression",
            "LICENSE",
            "NOTICE",
        )
        missing = [t for t in wanted if t not in about]
        page.click("#about .about-close button")
        page.wait_for_function("!document.querySelector('#about').open", timeout=5000)
        check("About panel has the credits and disclaimer, and closes", not missing, missing)

        # The sim runs: the bundle's suggested ignition, then Play.
        pick(page, f"bundle:{PROC}")
        page.wait_for_function(
            "n => window.simfire.sim && window.simfire.meta?.name === n",
            arg=PROC,
            timeout=30000,
        )
        page.click("#play")
        page.wait_for_function("window.simfire.sim.stats().time > 30", timeout=30000)
        page.click("#play")
        stats = page.evaluate("() => simfire.sim.stats()")
        shown = page.text_content("#stat-area")
        check(
            "sim runs (clock advances, area burns)",
            stats["time"] > 30 and stats["areaHa"] > 0 and shown not in ("", "0"),
            f"{stats['time']:.0f} min, {stats['areaHa']:.1f} ha, shown {shown} ha",
        )
        credit = weather_credit(page)
        check(
            "weather credit: every model's for a scenario without a replay",
            credit == "all",
            credit,
        )

        # The map fills the view on load and refits when the view changes size, until the
        # user zooms (the canvas starts at the HTML default 300x150; a scenario that loaded
        # before the first layout used to stay fitted to that).
        fill = """() => {
            const c = document.querySelector('#map'), v = simfire.view, l = simfire.land;
            return Math.max(l.width * v.scale / c.width, l.height * v.scale / c.height);
        }"""
        loaded = page.evaluate(fill)
        page.set_viewport_size({"width": 900, "height": 700})
        page.wait_for_timeout(300)
        resized = page.evaluate(fill)
        box = page.locator("#map").bounding_box()
        page.mouse.move(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)
        page.mouse.wheel(0, -300)
        page.wait_for_timeout(100)
        zoomed = page.evaluate("() => simfire.view.scale")
        page.set_viewport_size({"width": 1280, "height": 720})
        page.wait_for_timeout(300)
        kept = page.evaluate("() => simfire.view.scale")
        check(
            "map fills the view on load and on resize; a user zoom survives a resize",
            0.9 < loaded < 1.0 and 0.9 < resized < 1.0 and abs(kept - zoomed) < 1e-9,
            f"fill {loaded:.3f} loaded, {resized:.3f} resized; zoom {zoomed:.3f} -> {kept:.3f}",
        )
        # Back to a fitted view for the checks below, which draw at screen positions.
        page.evaluate("() => { simfire.viewTouched = false; }")
        page.set_viewport_size({"width": 1279, "height": 720})
        page.wait_for_timeout(200)
        page.set_viewport_size({"width": 1280, "height": 720})
        page.wait_for_timeout(300)

        # Scale bar and north arrow: a procedural bundle has no georeference (grid north).
        bar = page.evaluate(
            "() => ({shown: !document.querySelector('#mapinfo').hidden,"
            " label: document.querySelector('#scalebar-label').textContent,"
            " width: document.querySelector('#scalebar-bar').getBoundingClientRect().width,"
            " north: document.querySelector('#north-label').textContent})"
        )
        check(
            "scale bar and grid-north arrow on a procedural map",
            bar["shown"]
            and re.fullmatch(r"\d+(\.\d+)? k?m", bar["label"])
            and 10 < bar["width"] <= 121
            and bar["north"] == "grid N",
            bar,
        )

        # Time scrubber: a past view burns less, and the right end is live again.
        page.click("#step")
        live = page.evaluate(
            "() => simfire.sim.arrival().filter(a => a <= simfire.sim.time).length"
        )
        page.evaluate(
            "() => { const s = document.querySelector('#scrub'); s.value = 300;"
            " s.dispatchEvent(new Event('input')); }"
        )
        page.wait_for_timeout(300)
        past = page.evaluate(
            "() => ({t: simfire.scrubT, burned: simfire.shownBurned,"
            " area: document.querySelector('#stat-area').textContent})"
        )
        page.evaluate(
            "() => { const s = document.querySelector('#scrub'); s.value = s.max;"
            " s.dispatchEvent(new Event('input')); }"
        )
        page.wait_for_timeout(300)
        back = page.evaluate("() => ({t: simfire.scrubT, burned: simfire.shownBurned})")
        check(
            "scrubber shows a past time and returns to live",
            past["t"] is not None
            and 0 < past["burned"] < live
            and back["t"] is None
            and back["burned"] == live,
            f"live {live} cells, at {past['t']:.0f} min {past['burned']}, back {back['burned']}"
            if past["t"] is not None
            else past,
        )

        # Run link: ignite, cut a line, change the wind, snapshot, run on, restore, run on;
        # the link opened in a new page rebuilds the same run.
        page.click("#reset")
        page.mouse.click(*cell_point(page, 30, 40))
        draw_line(page, "dozer", (62, 20), (66, 80))
        page.click("#step")
        page.evaluate(
            "() => { const w = document.querySelector('#wind'); w.value = 28;"
            " w.dispatchEvent(new Event('input')); }"
        )
        page.wait_for_function("!simfire.weatherDirty", timeout=5000)
        page.click("#snapshot")
        page.click("#step")
        page.click("#restore")
        page.wait_for_function("!simfire.weatherDirty", timeout=5000)
        page.click("#step")
        page.click("#step")
        want = run_fingerprint(page)
        link = copy_link(page)
        got = open_link(browser, link, watch, want, PROC, 60000)
        check(
            "run link rebuilds the same run",
            same_run(got, want) and {"i", "l", "w"} <= set(want["actions"]),
            f"{len(link)} chars, {want['time']:.0f} min, {want['areaHa']:.2f} ha,"
            f" actions {want['actions']}" + ("" if same_run(got, want) else f"; rebuilt {got}"),
        )

        # Input during a rebuild can't change it: slow the rebuild's yields so it is
        # caught mid-way, then press Play (button and space), click to ignite and move
        # the wind slider. The rebuilt run must still match, and the inputs unlock after.
        slow = browser.new_page()
        watch(slow)
        slow.add_init_script(
            "{ const st = window.setTimeout;"
            " window.setTimeout = (f, d, ...a) => st(f, Math.max(d || 0, 250), ...a); }"
        )
        slow.goto(link)
        slow.wait_for_function("window.simfire?.rebuilding", timeout=60000, polling=20)
        locked = slow.evaluate("() => document.querySelector('#play').disabled")
        slow.evaluate("() => document.querySelector('#play').click()")
        slow.keyboard.press(" ")
        slow.mouse.click(*cell_point(slow, 70, 30))
        box = slow.locator("#wind").bounding_box()
        slow.mouse.click(box["x"] + box["width"] * 0.1, box["y"] + box["height"] / 2)
        slow.wait_for_function("!simfire.rebuilding", timeout=60000)
        slow.wait_for_timeout(500)  # a Play that got through would advance the clock now
        got = run_fingerprint(slow)
        after = slow.evaluate(
            "() => ({playing: simfire.playing, play: document.querySelector('#play').disabled,"
            " wind: document.querySelector('#wind').disabled})"
        )
        slow.close()
        check(
            "input during a rebuild doesn't change the run",
            locked
            and same_run(got, want)
            and after == {"playing": False, "play": False, "wind": False},
            f"locked {locked}, after {after}" + ("" if same_run(got, want) else f"; rebuilt {got}"),
        )

        # Hostile or broken links are refused with an error, and the page stays usable.
        for label, payload in bad_links(PROC).items():
            ok, detail = refuses_link(browser, link.split("#")[0], payload, watch)
            check(f"bad run link refused: {label}", ok, detail)

        # A hashchange switches scenario, to a procedural key or a bundle name.
        page.evaluate("() => { location.hash = 'proc:7'; }")
        page.wait_for_function(
            "() => simfire.meta?.name === 'Procedural hills (seed 7)' && simfire.sim",
            timeout=30000,
        )
        page.evaluate("n => { location.hash = encodeURIComponent(n); }", PROC)
        page.wait_for_function(
            "n => simfire.meta?.name === n && simfire.sim", arg=PROC, timeout=30000
        )
        check("hashchange switches scenario", True)
        check(
            "GeoJSON needs a georeference (off for a procedural map)",
            page.evaluate("() => document.querySelector('#geojson').disabled"),
        )

        # 3D view on a procedural map: grid-north compass that turns with the camera,
        # and Reset view by key and button.
        page.click("#view3d")
        page.wait_for_function("simfire.view3d && simfire.terrain?.cam", timeout=10000)
        page.wait_for_timeout(200)
        start = compass_3d(page)
        orbit_3d(page)
        turned = compass_3d(page)
        page.keyboard.press("0")
        page.wait_for_timeout(200)
        by_key = compass_3d(page)
        orbit_3d(page)
        page.click("#reset-view")
        page.wait_for_timeout(200)
        by_button = compass_3d(page)
        check(
            "3D compass (grid N) turns with the camera",
            start["shown"]
            and start["label"] == "grid N"
            and start["angle"] == 0
            and turned["yaw"] != 0
            and abs(turned["angle"] - turned["yaw"]) < 1e-12
            and f"rotate({turned['angle']}rad)" == turned["transform"],
            f"yaw {turned['yaw']:.3f} -> compass {turned['transform']}",
        )
        check(
            "3D Reset view (key 0 and button) restores the starting camera",
            start["home"]
            and not turned["home"]
            and by_key["home"]
            and by_key["angle"] == 0
            and by_button["home"],
            {"turned": turned["home"], "key": by_key["home"], "button": by_button["home"]},
        )
        page.click("#view3d")
        page.wait_for_timeout(200)
        flat = page.evaluate(
            "() => ({info3d: document.querySelector('#info3d').hidden,"
            " mapinfo: !document.querySelector('#mapinfo').hidden,"
            " north: document.querySelector('#north-label').textContent})"
        )
        check(
            "back in 2D: 3D compass hidden, 2D north arrow shown",
            flat == {"info3d": True, "mapinfo": True, "north": "grid N"},
            flat,
        )

        if replay:
            # Pick the replay bundle, then another before it loads: the latter wins.
            pick(page, replay)
            pick(page, f"bundle:{PROC}")
            page.wait_for_timeout(3000)
            race = page.evaluate("() => ({replay: !!simfire.replay, name: simfire.meta?.name})")
            check(
                "switch during load ends on the newest pick",
                race == {"replay": False, "name": PROC},
                race,
            )

            # Reset while a bundle loads must not stop the render loop. The legacy bundle
            # (no precomputed spin-up) conditions its fuels in the page.
            pick(page, f"bundle:{LEGACY}")
            page.evaluate("() => document.querySelector('#reset')?.click()")
            # While the fuels condition, the landscape is on the canvas (not blank).
            page.wait_for_function(
                "simfire.spinSim && simfire.spinFrames > 0", timeout=60000, polling=50
            )
            pixel = page.evaluate(
                "() => { const c = document.querySelector('#map');"
                " const p = c.getContext('2d').getImageData(c.width >> 1, c.height >> 1, 1, 1);"
                " return [...p.data]; }"
            )
            busy = page.text_content("#busy") or ""
            check(
                "landscape drawn during the fuel spin-up (legacy bundle)",
                pixel[:3] != [11, 12, 13] and "Conditioning" in busy,
                f"center pixel {pixel[:3]}; {busy.strip()[:60]}",
            )
            spun = wait_replay(page, LEGACY)
            check("render loop survives Reset during a load", loop_alive(page))
            dice = replay_dice(page)
            check(
                "legacy bundle: spin-up in the page; Dice equals Ref exactly",
                spun["source"] == "spin-up" and same_dice(dice),
                f"{spun}; dice/ref {dice}",
            )
            credit = weather_credit(page)
            check(
                "weather credit: ERA5 for a bundle with no weather model",
                credit == "era5",
                credit,
            )
            info = page.text_content("#replay-info") or ""
            check(
                "replay description: the nearest rule for a bundle with no ignition rule",
                NEAREST_TEXT in info and REGION_TEXT not in info,
                info,
            )
            # The page's spin-up is the exported state up to float rounding: the wasm build
            # uses Rust's own libm (exp, sin, cos), not the native one, so a few values
            # differ in the last bit of a float32.
            same = page.evaluate(
                """async f => {
                  const b = new Float32Array(await (await fetch('scenarios/' + f)).arrayBuffer());
                  const a = simfire.replay.spinState.dead;
                  let diff = 0, maxRel = 0;
                  for (let k = 0; k < b.length; k++) {
                    if (a[k] === b[k]) continue;
                    diff++;
                    maxRel = Math.max(maxRel, Math.abs(a[k] - b[k]) / Math.abs(b[k]));
                  }
                  return { values: b.length, diff, maxRel, n: a.length === b.length }; }""",
                f"{REPLAY}.spinup.bin",
            )
            check(
                "in-page spin-up equals the exported spinup.bin to float32 rounding",
                same["n"] and same["maxRel"] <= 4e-7,
                same,
            )
            # A second load of the legacy bundle in this browser reads IndexedDB.
            again = context.new_page()
            watch(again)
            again.goto(f"{url.split('#')[0]}#{LEGACY}")
            cached = wait_replay(again, LEGACY)
            check(
                "legacy bundle, second load: spin-up from IndexedDB, none run",
                cached["source"] == "cache" and cached["frames"] == 0,
                cached,
            )
            again.close()

            # A bundle recording HRRR weather shows the HRRR credit alone, and one recording
            # the region ignition rule describes it.
            pick(page, f"bundle:{HRRR}")
            wait_replay(page, HRRR)
            credit = weather_credit(page)
            check("weather credit: HRRR for an HRRR bundle", credit == "hrrr", credit)
            info = page.text_content("#replay-info") or ""
            check(
                "replay description: the region rule for a region bundle",
                REGION_TEXT in info and NEAREST_TEXT not in info,
                info,
            )

            # A weather model and ignition rule the viewer doesn't know (Object.prototype
            # names): every model's credit, and a neutral ignition description.
            pick(page, f"bundle:{ODD_RULE}")
            wait_replay(page, ODD_RULE)
            credit = weather_credit(page)
            info = page.text_content("#replay-info") or ""
            check(
                "unknown weather model and ignition rule ('constructor') fall back",
                credit == "all" and UNKNOWN_TEXT in info and "function" not in info,
                f"credit {credit}; {info}",
            )

            # The current bundle ignites from its precomputed state: no spin-up.
            pick(page, replay)
            pre = wait_replay(page, REPLAY)
            dice = replay_dice(page)
            check(
                "precomputed bundle: no spin-up; Dice equals Ref exactly",
                pre["source"] == "bundle" and pre["frames"] == 0 and same_dice(dice),
                f"{pre}; dice/ref {dice}",
            )
            credit = weather_credit(page)
            check("weather credit: ERA5 for an ERA5 bundle", credit == "era5", credit)
            info = page.text_content("#replay-info") or ""
            check(
                "replay description: the nearest rule for a nearest bundle",
                NEAREST_TEXT in info and REGION_TEXT not in info,
                info,
            )
            page.click("#reset")
            page.wait_for_function("simfire.sim && simfire.sim.time === simfire.timeOffset")

            # Georeferenced: true north and the burned area as GeoJSON.
            north = page.text_content("#north-label")
            check("north arrow on a georeferenced map", north == "N", north)
            page.click("#view3d")
            page.wait_for_function("simfire.view3d && simfire.terrain?.cam", timeout=10000)
            orbit_3d(page)
            geo = compass_3d(page)
            page.click("#view3d")
            check(
                "3D compass shows true north on a georeferenced map",
                geo["label"] == "N"
                and geo["north"] not in (None, 0)
                and abs(geo["angle"] - (geo["yaw"] + geo["north"])) < 1e-12,
                f"yaw {geo['yaw']:.3f} + north {geo['north']:.5f} -> {geo['angle']:.5f}",
            )
            page.click("#step")
            page.click("#step")
            area = page.evaluate("() => simfire.sim.stats().areaHa")
            with page.expect_download() as dl:
                page.click("#geojson")
            fc = json.loads(Path(dl.value.path()).read_text())
            feature = fc["features"][0]
            geom = feature["geometry"]
            meta = page.evaluate("() => simfire.meta.corners")
            lons = [c[0] for c in meta]
            lats = [c[1] for c in meta]
            pts = [pt for poly in geom["coordinates"] for ring in poly for pt in ring]
            closed = all(ring[0] == ring[-1] for poly in geom["coordinates"] for ring in poly)
            inside = all(
                min(lons) <= x <= max(lons) and min(lats) <= y <= max(lats) for x, y in pts
            )
            check(
                "GeoJSON download has the burned polygons",
                fc["type"] == "FeatureCollection"
                and geom["type"] == "MultiPolygon"
                and len(geom["coordinates"]) >= 1
                and closed
                and inside
                and abs(feature["properties"]["area_ha"] - area) < 0.01,
                f"{len(geom['coordinates'])} polygon(s), {len(pts)} vertices,"
                f" {feature['properties']['area_ha']} ha (sim {area:.2f})",
            )

            # A replay-mode run link: the new page spins up, then rebuilds.
            draw_line(page, "dozer", (112, 70), (112, 130))
            page.click("#step")
            want = run_fingerprint(page)
            link = copy_link(page)
            name = page.evaluate("() => simfire.meta.name")
            got = open_link(browser, link, watch, want, name, 180000)
            check(
                "replay-mode run link rebuilds the same run",
                same_run(got, want) and "l" in want["actions"],
                f"{want['areaHa']:.2f} ha, actions {want['actions']}"
                + ("" if same_run(got, want) else f"; rebuilt {got}"),
            )

        # The scenario gallery (N18): every checked-in bundle loads from its .gz files.
        gallery = page.evaluate("async () => (await fetch('gallery/index.json')).json()")
        opts = page.eval_on_selector_all("#scenario option", "os => os.map(o => o.value)")
        check(
            "gallery bundles listed",
            gallery and all(f"gallery:{e['name']}" in opts for e in gallery),
            [e["name"] for e in gallery],
        )
        for e in gallery:
            name = e["name"]
            pick(page, f"gallery:{name}")
            if e["replay"]:
                got = wait_replay(page, name)
                ok = got["source"] == "bundle" and got["frames"] == 0
            else:
                page.wait_for_function(
                    "n => window.simfire?.sim && simfire.meta?.name === n", arg=name, timeout=30000
                )
                got, ok = "", True
            shown = page.evaluate(
                "() => ({about: document.querySelector('#scenario-about').hidden ? null"
                " : document.querySelector('#scenario-about').textContent,"
                " error: !document.querySelector('#error').hidden,"
                " size: [simfire.land.width, simfire.land.height],"
                " model: simfire.meta.replay?.weather.source.model ?? null})"
            )
            # The gallery is built on the default (ERA5) weather, and records it.
            credit = weather_credit(page)
            want_credit = ("era5", "era5") if e["replay"] else ("all", None)
            check(
                f"gallery {name}: loads from .gz"
                + (", ignites from its palette spin-up" if e["replay"] else ""),
                ok
                and not shown["error"]
                and (credit, shown["model"]) == want_credit
                and shown["about"] == e["about"]
                and shown["size"] == [e["width"], e["height"]]
                and max(shown["size"]) <= 600,
                f"{shown['size'][0]}x{shown['size'][1]}, {e['bytes']:,} bytes"
                + (f"; {got}" if got else ""),
            )
        gz = [r for r in requests if "/gallery/" in r and r.endswith(".gz")]
        check("gallery files fetched compressed", gz, len(gz))
        # The smallest replay bundle: the viewer's Dice equals the stored Ref exactly.
        small = min((e for e in gallery if e["replay"]), key=lambda e: e["width"] * e["height"])
        pick(page, f"gallery:{small['name']}")
        wait_replay(page, small["name"])
        dice = replay_dice(page)
        check(
            f"gallery {small['name']}: Dice equals Ref exactly",
            same_dice(dice),
            f"dice/ref {dice}",
        )
        # URL fragments: a bare name prefers a local export, #gallery:<name> the gallery.
        for frag in ("julian", REPLAY, f"gallery:{REPLAY}"):
            want = next(k for k in (f"bundle:{frag}", f"gallery:{frag}", frag) if k in opts)
            page.evaluate("f => { location.hash = '#' + f; }", frag)
            page.wait_for_function(
                "([k, n]) => document.querySelector('#scenario').value === k"
                " && simfire.meta?.name === n && simfire.sim",
                arg=[want, want.split(":", 1)[1]],
                timeout=30000,
            )
            check(f"#{frag} opens {want}", True)

        # A missing bundle shows an HTTP error, and a later valid pick still works.
        pick(page, f"bundle:{MISSING}")
        page.wait_for_function("!document.querySelector('#error').hidden", timeout=10000)
        err = page.text_content("#error") or ""
        check("missing bundle shows the HTTP error", "HTTP 404" in err, err.strip()[:80])
        pick(page, f"bundle:{PROC}")
        page.wait_for_function("n => window.simfire.meta?.name === n", arg=PROC, timeout=30000)
        recovered = loop_alive(page) and page.evaluate(
            "() => document.querySelector('#error').hidden"
        )
        check("viewer recovers after the error", recovered)

        # Scenario names are URL-encoded before they reach fetch().
        pick(page, f"bundle:{ODD_NAME}")
        page.wait_for_function("!document.querySelector('#error').hidden", timeout=10000)
        encoded = [r for r in requests if "/scenarios/a%20b%23c%3Fd.json" in r]
        raw = [r for r in requests if "/scenarios/a b" in r or "/scenarios/a%20b#" in r]
        check("scenario names are URL-encoded", encoded and not raw, encoded or raw)

        if docs:
            check_docs_site(context, url, check, watch, requests)

        # Nothing the pages load comes from another host (no CDNs, fonts or analytics).
        origin = "/".join(url.split("/")[:3]) + "/"
        external = sorted(
            {r for r in requests if r.startswith(("http:", "https:")) and not r.startswith(origin)}
        )
        check("no requests to other hosts", not external, external[:5])

        # A stale simfire.wasm (no version export, or another version) names the fix.
        # These pages fail to start by design, so their errors aren't collected.
        for label, body in (("no ABI version", WASM_NO_VERSION), ("ABI 999", WASM_VERSION_999)):
            stale = browser.new_page()
            stale.route(
                "**/simfire.wasm",
                functools.partial(_fulfill, body=body, content_type="application/wasm"),
            )
            stale.goto(url)
            stale.wait_for_function("!document.querySelector('#error').hidden", timeout=10000)
            err = stale.text_content("#error") or ""
            check(
                f"stale wasm ({label}) shows the rebuild message",
                "web/simfire.wasm is out of date: run tools/build_web.sh" in err,
                err.strip()[:110],
            )
            stale.close()

        browser.close()

    # Only the two bundles the test asked for may 404.
    expected = ("/scenarios/" + MISSING + ".", "/scenarios/a%20b%23c%3Fd.")
    unexpected = [e for e in console_errors if not any(x in e for x in expected)]
    check("no console errors", not unexpected, unexpected[:5])
    check("no uncaught exceptions", not page_errors, page_errors[:5])
    return all(checks.values())


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--url", help="test this running viewer instead of a temporary copy")
    ap.add_argument("--no-build", action="store_true", help="don't rebuild web/simfire.wasm")
    ap.add_argument("--headed", action="store_true", help="show the browser")
    ap.add_argument(
        "--site",
        metavar="DIR",
        help="test an assembled Pages site (tools/build_site.sh's _site/), docs included",
    )
    ap.add_argument(
        "--base",
        default="simfire",
        help="with --site: the subpath to serve it under, as GitHub Pages does (default: "
        "simfire; '' for the server root)",
    )
    ap.add_argument(
        "--timeout-scale",
        type=float,
        default=1.0,
        help="multiply the replay spin-up wait (120 s) by this, for slow machines",
    )
    args = ap.parse_args(argv)
    global TIMEOUT_SCALE
    TIMEOUT_SCALE = args.timeout_scale

    try:
        import playwright  # noqa: F401
    except ImportError:
        print(
            "web_smoke needs Playwright: uv run --no-sync --with playwright python "
            "tools/web_smoke.py",
            file=sys.stderr,
        )
        return 2

    if args.url:
        ok = run_checks(args.url, args.headed)
    elif args.site:
        # The assembled Pages site (tools/build_site.sh), served under a subpath the way
        # GitHub Pages serves a project site, plus the test scenarios.
        site_dir = Path(args.site).resolve()
        if not (site_dir / "simfire.wasm").exists() or not (site_dir / "docs").is_dir():
            print(f"{site_dir} isn't an assembled site: run tools/build_site.sh", file=sys.stderr)
            return 2
        base = args.base.strip("/")
        with tempfile.TemporaryDirectory(prefix="simfire-site-smoke.") as tmp:
            site = Path(tmp) / base if base else Path(tmp) / "root"
            shutil.copytree(site_dir, site)
            export_scenarios(site / "scenarios")
            httpd, url = serve(site.parent if base else site)
            try:
                ok = run_checks(url + (f"{base}/" if base else ""), args.headed, docs=True)
            finally:
                httpd.shutdown()
    else:
        if not args.no_build:
            subprocess.run([str(ROOT / "tools" / "build_web.sh")], check=True, cwd=ROOT)
        if not (WEB / "simfire.wasm").exists():
            print("web/simfire.wasm is missing: run tools/build_web.sh", file=sys.stderr)
            return 2
        with tempfile.TemporaryDirectory(prefix="simfire-web-smoke.") as tmp:
            site = Path(tmp) / "web"
            shutil.copytree(WEB, site, ignore=shutil.ignore_patterns("scenarios", "dist"))
            export_scenarios(site / "scenarios")
            httpd, url = serve(site)
            try:
                ok = run_checks(url, args.headed)
            finally:
                httpd.shutdown()
    print("RESULT", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
