"""Real-world data sources: LANDFIRE fuels and terrain, WFIGS fire perimeters, Open-Meteo
historical weather, NASA FIRMS satellite fire detections (optional, needs a key)."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path


def cache_root() -> Path:
    """Root of SimFire's download cache: ``$SIMFIRE_CACHE/simfire``,
    ``$XDG_CACHE_HOME/simfire`` or ``~/.cache/simfire``. Each source uses a subdirectory."""
    base = os.environ.get("SIMFIRE_CACHE") or os.environ.get("XDG_CACHE_HOME")
    return Path(base) / "simfire" if base else Path.home() / ".cache" / "simfire"


def http_client(timeout: float = 60.0):
    """An HTTP client with a generic User-Agent (no personal data is sent)."""
    import httpx

    return httpx.Client(timeout=timeout, follow_redirects=True, headers={"User-Agent": "simfire"})


def atomic_write(path: str | Path, data: str | bytes) -> Path:
    """Write ``data`` to ``path`` through a temporary file in the same directory and an
    atomic rename, so an interrupted write never leaves a truncated cache file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".part")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data.encode() if isinstance(data, str) else data)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
    return path
