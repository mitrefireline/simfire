"""Client for the LANDFIRE Product Service (LFPS) v2 job API.

LFPS clips national LANDFIRE rasters to an area of interest and returns a multi-band
GeoTIFF in a local equal-area (Albers) projection at 30 m, which SimFire can use
directly. Jobs need only an email address, no key. The address is read, in order, from the
``email`` argument, the ``SIMFIRE_LANDFIRE_EMAIL`` environment variable, or
``landfire_email`` in ``~/.config/simfire/config.toml``.

API (reverse-engineered from https://lfps.usgs.gov, Dec 2026):
  POST /api/job/submit   JSON {Layer_List, Area_of_Interest "W S E N", Email, ...} -> {jobId}
  GET  /api/job/status?JobId=...  -> {status, messages, outputFile}
  GET  /api/products     -> {products: [{layerName, acronym, version, conus, ...}]}
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import time
import tomllib
import zipfile
from collections.abc import Sequence
from pathlib import Path

from simfire.data import atomic_write, cache_root, http_client

BASE_URL = "https://lfps.usgs.gov/api"
#: Hosts (and their subdomains) a job's ``outputFile`` may point at. The URL comes from the
#: server's JSON, so it is checked before anything is downloaded from it.
OUTPUT_HOSTS = ("usgs.gov",)
#: Largest output zip accepted (bytes). LFPS zips for replay frames run to hundreds of MB.
MAX_DOWNLOAD_BYTES = 4 << 30

#: Layers fetched by default: fuels, elevation and canopy (cover, height, base height,
#: bulk density). Canopy base height and bulk density are kept for crown fire modeling.
DEFAULT_LAYERS: tuple[str, ...] = (
    "LF2025_FBFM40",
    "LF2020_Elev",
    "LF2025_CC",
    "LF2025_CH",
    "LF2025_CBH",
    "LF2025_CBD",
)

#: LANDFIRE versions that LFPS serves for CONUS fuels and canopy (Dec 2026). A version
#: "LFyyyy" maps vegetation and fuels after disturbances through the end of yyyy.
FUEL_VERSIONS: tuple[int, ...] = (2016, 2023, 2024, 2025)


def prefire_layers(fire_year: int) -> tuple[str, ...]:
    """Default layers from the newest LANDFIRE version that predates a fire in ``fire_year``.

    Newer versions already show the fire's own scar (grass where shrubs burned), so a
    replay must use fuels mapped before the fire.
    """
    older = [v for v in FUEL_VERSIONS if v < fire_year]
    if not older:
        raise ValueError(f"no LANDFIRE fuel version predates {fire_year} (have {FUEL_VERSIONS})")
    v = max(older)
    return tuple(
        name if name.endswith("_Elev") else name.replace("LF2025_", f"LF{v}_")
        for name in DEFAULT_LAYERS
    )


#: Status polling starts at ``poll_interval`` and slows by this factor per poll, up to
#: :data:`MAX_POLL_INTERVAL` seconds, so a long LFPS queue isn't polled every few seconds.
POLL_BACKOFF = 1.5
MAX_POLL_INTERVAL = 60.0


def poll_delays(first: float, timeout: float):
    """Seconds to wait before each status poll: ``first``, growing by :data:`POLL_BACKOFF`
    up to :data:`MAX_POLL_INTERVAL`, until they add up to ``timeout``."""
    delay, total = max(first, 0.5), 0.0
    while total < timeout:
        yield delay
        total += delay
        delay = min(delay * POLL_BACKOFF, MAX_POLL_INTERVAL)


#: Consecutive unusable status responses (HTTP error, non-JSON body, dropped connection)
#: tolerated while polling; LFPS occasionally answers one poll with a 502 or an HTML page.
MAX_BAD_POLLS = 5

_TERMINAL_OK = {"Succeeded"}
_TERMINAL_FAIL = {"Failed", "Cancelled", "Canceled", "TimedOut", "Deleted"}


class LandfireError(RuntimeError):
    pass


def default_cache_dir() -> Path:
    return cache_root() / "landfire"


def resolve_email(email: str | None = None) -> str:
    if email:
        return email
    if env := os.environ.get("SIMFIRE_LANDFIRE_EMAIL"):
        return env
    cfg = Path.home() / ".config" / "simfire" / "config.toml"
    if cfg.exists():
        with cfg.open("rb") as f:
            if found := tomllib.load(f).get("landfire_email"):
                return str(found)
    raise LandfireError(
        "LANDFIRE requires an email address: pass email=..., set SIMFIRE_LANDFIRE_EMAIL, "
        'or add landfire_email = "you@example.com" to ~/.config/simfire/config.toml'
    )


def _client(timeout: float = 60.0):
    return http_client(timeout)


def products() -> list[dict]:
    """List all LANDFIRE products available from LFPS."""
    with _client() as c:
        r = c.get(f"{BASE_URL}/products", follow_redirects=False)
        if r.is_redirect:
            raise LandfireError(
                f"LFPS products request was redirected ({r.status_code}) to "
                f"{r.headers.get('location')!r}"
            )
        r.raise_for_status()
        return r.json()["products"]


def _format_bbox(bbox: Sequence[float]) -> str:
    west, south, east, north = (float(v) for v in bbox)
    if not (-180 <= west < east <= 180 and -90 <= south < north <= 90):
        raise ValueError(f"bbox must be (west, south, east, north) in degrees, got {bbox}")
    return f"{west:.6f} {south:.6f} {east:.6f} {north:.6f}"


def cache_key(bbox: Sequence[float], layers: Sequence[str]) -> str:
    payload = json.dumps({"aoi": _format_bbox(bbox), "layers": sorted(layers)})
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


def fetch(
    bbox: Sequence[float],
    *,
    layers: Sequence[str] = DEFAULT_LAYERS,
    email: str | None = None,
    cache_dir: Path | str | None = None,
    poll_interval: float = 5.0,
    timeout: float = 900.0,
    progress=None,
) -> Path:
    """Fetch LANDFIRE layers for ``bbox`` = (west, south, east, north) in WGS84 degrees.

    Returns the path of a cached multi-band GeoTIFF (band descriptions are layer names).
    Repeated calls with the same bbox and layers are served from the cache.
    """
    cache = Path(cache_dir) if cache_dir else default_cache_dir()
    out_dir = cache / cache_key(bbox, layers)
    tif = out_dir / "landfire.tif"
    if tif.exists():
        return tif

    say = progress or (lambda msg: None)
    body = {
        "Layer_List": ";".join(layers),
        "Area_of_Interest": _format_bbox(bbox),
        "Email": resolve_email(email),
    }
    with _client() as c:
        # No redirects: a 307 or 308 would re-send the body, email included, to another URL.
        r = c.post(f"{BASE_URL}/job/submit", json=body, follow_redirects=False)
        if r.is_redirect:
            raise LandfireError(
                f"LFPS job submission was redirected ({r.status_code}) to "
                f"{r.headers.get('location')!r}; not following it with the request body"
            )
        data = r.json() if r.headers.get("content-type", "").startswith("application/json") else {}
        job_id = data.get("jobId")
        if not job_id:
            msg = data.get("message")
            if isinstance(msg, list):
                msg = "; ".join(m.get("message", str(m)) for m in msg)
            raise LandfireError(
                f"LFPS job submission failed ({r.status_code}): {msg or r.text[:300]}"
            )
        say(f"LANDFIRE job {job_id} submitted")

        deadline = time.monotonic() + timeout
        delays = poll_delays(poll_interval, timeout)
        status: dict = {}
        bad = 0
        while time.monotonic() < deadline:
            status, problem = _poll(c, job_id)
            if problem:
                bad += 1
                say(f"LANDFIRE job {job_id}: bad status response ({problem}), retrying")
                if bad >= MAX_BAD_POLLS:
                    raise LandfireError(
                        f"LFPS job {job_id}: {bad} bad status responses in a row, last: {problem}"
                    )
            else:
                bad = 0
                state = status.get("status")
                say(f"LANDFIRE job {job_id}: {state}")
                if state in _TERMINAL_OK:
                    break
                if state in _TERMINAL_FAIL:
                    details = "; ".join(
                        m.get("description", "") for m in status.get("messages", [])[-5:]
                    )
                    raise LandfireError(f"LFPS job {job_id} {state}: {details}")
            remaining = max(deadline - time.monotonic(), 0.0)
            time.sleep(min(next(delays, MAX_POLL_INTERVAL), remaining))
        else:
            raise LandfireError(f"LFPS job {job_id} did not finish within {timeout:.0f} s")

        url = status.get("outputFile")
        if not url:
            raise LandfireError(f"LFPS job {job_id} succeeded but returned no output file")
        check_output_url(url)
        out_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryFile(dir=out_dir) as zf:
            _download(c, url, zf)
            with zipfile.ZipFile(zf) as z:
                names = [n for n in z.namelist() if n.lower().endswith(".tif")]
                if not names:
                    raise LandfireError(f"LFPS output for job {job_id} contains no GeoTIFF")
                _extract_atomic(z, names[0], tif)
    atomic_write(
        out_dir / "request.json",
        json.dumps({"job_id": job_id, "layers": list(layers), "bbox": list(bbox)}, indent=2),
    )
    return tif


def _poll(client, job_id: str) -> tuple[dict, str | None]:
    """One job status request: (status JSON, None), or ({}, what went wrong) for a response
    worth retrying rather than failing the whole job on."""
    import httpx

    try:
        r = client.get(f"{BASE_URL}/job/status", params={"JobId": job_id}, follow_redirects=False)
    except httpx.TransportError as e:
        return {}, f"{type(e).__name__}: {e}"
    if r.is_redirect:
        return {}, f"unexpected redirect ({r.status_code})"
    if r.status_code >= 400:
        return {}, f"HTTP {r.status_code}"
    try:
        status = r.json()
    except ValueError:
        return {}, f"not JSON: {r.text[:80]!r}"
    if not isinstance(status, dict):
        return {}, f"unexpected JSON: {str(status)[:80]}"
    return status, None


_CHUNK = 1 << 20


def check_output_url(url) -> None:
    """Refuse an output URL that isn't https on an :data:`OUTPUT_HOSTS` host."""
    import httpx

    try:
        u = httpx.URL(str(url))
        raw_host = (u.host or "").lower()
    except (httpx.InvalidURL, TypeError, ValueError, UnicodeError) as e:
        raise LandfireError(f"LFPS returned an unusable output URL {url!r}: {e}") from None
    host = raw_host[:-1] if raw_host.endswith(".") else raw_host
    if (
        u.scheme != "https"
        or u.username
        or u.password
        or not any(host == h or host.endswith("." + h) for h in OUTPUT_HOSTS)
    ):
        raise LandfireError(
            f"LFPS output URL {str(url)[:200]!r} is not https on {', '.join(OUTPUT_HOSTS)}; "
            "not downloading it (if LFPS has moved its downloads, add the host to OUTPUT_HOSTS)"
        )


#: Redirects followed when downloading an output file, each checked like the first URL.
MAX_REDIRECTS = 5


def _download(client, url: str, out) -> None:
    """Stream ``url`` into the binary file ``out`` (LFPS zips run to hundreds of MB, so the
    body is never held in memory), refusing more than :data:`MAX_DOWNLOAD_BYTES`. Redirects
    are followed by hand, and every hop must pass :func:`check_output_url`."""
    import httpx

    for _ in range(MAX_REDIRECTS + 1):
        check_output_url(url)
        try:
            with client.stream("GET", url, timeout=300, follow_redirects=False) as r:
                if r.is_redirect:
                    loc = r.headers.get("location")
                    if not loc:
                        raise LandfireError(
                            f"LFPS output download redirected ({r.status_code}) "
                            "with no Location header"
                        )
                    try:
                        url = str(r.url.join(loc))
                    except (httpx.InvalidURL, httpx.RemoteProtocolError, ValueError) as e:
                        raise LandfireError(
                            f"LFPS output download redirected to an unusable URL {loc!r}: {e}"
                        ) from None
                    continue
                r.raise_for_status()
                declared = r.headers.get("content-length")
                if declared and declared.isdigit() and int(declared) > MAX_DOWNLOAD_BYTES:
                    raise LandfireError(f"LFPS output is {int(declared):,} bytes, over the limit")
                total = 0
                for chunk in r.iter_bytes(_CHUNK):
                    total += len(chunk)
                    if total > MAX_DOWNLOAD_BYTES:
                        raise LandfireError(
                            f"LFPS output passed {MAX_DOWNLOAD_BYTES:,} bytes; stopped"
                        )
                    out.write(chunk)
                out.flush()
                out.seek(0)
                return
        except httpx.RemoteProtocolError as e:
            raise LandfireError(
                f"LFPS output download received an unusable redirect or response: {e}"
            ) from None
    raise LandfireError(f"LFPS output download redirected more than {MAX_REDIRECTS} times")


def _extract_atomic(z: zipfile.ZipFile, member: str, dest: Path) -> None:
    """Copy one zip member to ``dest`` in chunks through a temporary file and a rename."""
    fd, tmp = tempfile.mkstemp(dir=dest.parent, prefix=f".{dest.name}.", suffix=".part")
    try:
        total = 0
        with os.fdopen(fd, "wb") as f, z.open(member) as src:
            while chunk := src.read(_CHUNK):
                total += len(chunk)
                if total > MAX_DOWNLOAD_BYTES:
                    raise LandfireError(
                        f"LFPS extracted GeoTIFF passed {MAX_DOWNLOAD_BYTES:,} bytes; stopped"
                    )
                f.write(chunk)
        os.replace(tmp, dest)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
