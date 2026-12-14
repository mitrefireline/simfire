"""Regenerate the browser-viewer images in docs/media/ from real runs of the viewer.

Drives `web/` in headless Chromium, the way tools/web_smoke.py does, and saves:

* viewer-julian.gif: the Julian scenario burning, with a dozer line and the no-action compare
* viewer-3d.jpg: the same moment in the 3D terrain view
* viewer-replay.jpg: the 2024 Post Fire replayed against its mapped perimeters

Needs `web/simfire.wasm` (tools/build_web.sh) and the scenarios exported into
`web/scenarios/` (README quick start: `simfire export-web --scenario scenarios/julian
--ignite-lonlat=-116.585,33.095`, and `simfire export-web --replay
tests/data/replay_post_2024`). Python Playwright with Chromium, through uv:

    uv run --no-sync --with playwright python tools/readme_media.py

The runs are deterministic, but frame timing in the GIF depends on the machine.
"""

from __future__ import annotations

import functools
import http.server
import io
import math
import threading
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "web"
OUT = ROOT / "docs" / "media"


class _Quiet(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *args) -> None:
        pass


def serve() -> tuple[http.server.ThreadingHTTPServer, str]:
    handler = functools.partial(_Quiet, directory=str(WEB))
    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd, f"http://127.0.0.1:{httpd.server_address[1]}/"


def set_input(page, sel: str, value) -> None:
    page.evaluate(
        """([s, v]) => { const e = document.querySelector(s); e.value = v;
           e.dispatchEvent(new Event('input')); e.dispatchEvent(new Event('change')); }""",
        [sel, str(value)],
    )


def cell_point(page, x: float, y: float) -> tuple[float, float]:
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


def drag(page, tool: str, a, b) -> None:
    page.click(f".tools button[data-tool={tool}]")
    page.mouse.move(*cell_point(page, *a))
    page.mouse.down()
    page.mouse.move(*cell_point(page, *b), steps=16)
    page.mouse.up()
    page.click(".tools button[data-tool=ignite]")


def sim_time(page) -> float:
    return page.evaluate("() => simfire.sim.stats().time")


def run_to(page, minutes: float, frames: list | None = None) -> None:
    """Play until the clock passes `minutes`, grabbing map frames on the way."""
    page.click("#play")
    while sim_time(page) < minutes:
        if frames is not None:
            frames.append(page.locator("#view").screenshot())
        page.wait_for_timeout(250)
    page.click("#play")


def plan_line(arr: list[float], w: int, x0: int, y0: int, t_line: float, t_end: float, half: int):
    """A line across the fire's main run, at the point it reaches at `t_line`.

    `arr` holds the arrival times of a dry run with no action. The run's direction is from the
    ignition to the centroid of the cells that burned between `t_line` and `t_end`."""
    late = [(i % w, i // w) for i, a in enumerate(arr) if t_line < a <= t_end]
    cx = sum(c[0] for c in late) / len(late)
    cy = sum(c[1] for c in late) / len(late)
    d = math.hypot(cx - x0, cy - y0)
    dx, dy = (cx - x0) / d, (cy - y0) / d
    r = 1  # walk out along the run to where the dry run's fire arrives at t_line
    while arr[round(y0 + dy * r) * w + round(x0 + dx * r)] <= t_line:
        r += 1
    mx, my = x0 + dx * r, y0 + dy * r
    px, py = -dy, dx
    return (round(mx - px * half), round(my - py * half)), (
        round(mx + px * half),
        round(my + py * half),
    )


def zoom(page, x: int, y: int, notches: int) -> None:
    page.mouse.move(*cell_point(page, x, y))
    for _ in range(notches):
        page.mouse.wheel(0, -120)
        page.wait_for_timeout(100)


def wait_still(page) -> None:
    """Wait until the clock has stopped (a replay run reached its perimeter)."""
    last = -1.0
    while True:
        page.wait_for_timeout(1500)
        t = sim_time(page)
        if t == last:
            return
        last = t


def save_jpg(page, path: Path) -> None:
    Image.open(io.BytesIO(page.screenshot())).convert("RGB").save(path, quality=85, optimize=True)


def save_gif(frames: list[bytes], path: Path, width: int = 560) -> None:
    imgs = []
    for f in frames:
        im = Image.open(io.BytesIO(f)).convert("RGB")
        im = im.resize((width, round(im.height * width / im.width)), Image.LANCZOS)
        imgs.append(im.quantize(colors=128, method=Image.Quantize.MEDIANCUT))
    imgs += [imgs[-1]] * 6  # hold the last frame
    imgs[0].save(path, save_all=True, append_images=imgs[1:], duration=120, loop=0, optimize=True)


def main() -> None:
    from playwright.sync_api import sync_playwright

    OUT.mkdir(parents=True, exist_ok=True)
    httpd, url = serve()
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(
                args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader"]
            )
            page = browser.new_page(viewport={"width": 1440, "height": 900}, device_scale_factor=1)
            page.on("pageerror", lambda e: print("page error:", e))

            # Julian: a 15 mph northeast wind in dry fuels.
            page.goto(url + "#julian")
            page.wait_for_function(
                "window.simfire?.sim && simfire.meta?.name === 'julian'", timeout=60000
            )
            set_input(page, "#moisture", "dry")
            set_input(page, "#wind", 15)
            set_input(page, "#dir", 45)
            set_input(page, "#speed", 60)
            page.click("#reset")
            page.wait_for_function("window.simfire?.sim", timeout=60000)
            x0, y0 = page.evaluate("() => simfire.meta.ignition")
            zoom(page, x0, y0 + 60, 1)
            run_to(page, 480)  # dry run, no action: where does the fire go?
            w, arr = page.evaluate("() => [simfire.meta.width, Array.from(simfire.sim.arrival())]")
            a, b = plan_line(arr, w, x0, y0, t_line=150, t_end=480, half=60)
            page.click("#reset")
            page.wait_for_function("simfire.sim.stats().time === 0", timeout=60000)
            frames: list[bytes] = []
            run_to(page, 90, frames)
            page.click("#snapshot")
            page.check("#compare")
            drag(page, "dozer", a, b)
            run_to(page, 480, frames)
            save_gif(frames[:: max(1, len(frames) // 40)], OUT / "viewer-julian.gif")

            page.keyboard.press("t")
            page.wait_for_timeout(2500)
            save_jpg(page, OUT / "viewer-3d.jpg")
            page.keyboard.press("t")  # back to 2D: the viewer remembers the choice
            page.wait_for_timeout(500)

            # Post Fire 2024 replay: fuels spin up, then run to the fourth mapped perimeter.
            page.goto(url + "#post-2024")
            page.wait_for_function("window.simfire?.sim && simfire.replay", timeout=600000)
            for _ in range(4):
                t0 = sim_time(page)
                page.click("#replay-next")
                page.wait_for_function(
                    "t0 => simfire.sim.stats().time > t0", arg=t0, timeout=600000
                )
                wait_still(page)
            save_jpg(page, OUT / "viewer-replay.jpg")
            browser.close()
    finally:
        httpd.shutdown()
    for f in sorted(OUT.glob("viewer-*")):
        print(f"{f.relative_to(ROOT)}: {f.stat().st_size / 1024:.0f} KB")


if __name__ == "__main__":
    main()
