"""Raster rendering of landscapes and fires (NumPy only; Pillow for saving)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from simfire._core import Landscape, Simulation

# Base colors by fuel family (sRGB 0-255).
_FAMILIES = [
    (range(1, 4), (201, 196, 120)),  # FBFM13 grass
    (range(4, 8), (128, 136, 76)),  # FBFM13 shrub
    (range(8, 11), (64, 104, 66)),  # FBFM13 timber
    (range(11, 14), (139, 112, 80)),  # FBFM13 slash
    (range(101, 110), (206, 198, 118)),  # GR grass
    (range(121, 125), (176, 172, 98)),  # GS grass-shrub
    (range(141, 150), (122, 132, 72)),  # SH shrub
    (range(161, 166), (84, 118, 72)),  # TU timber-understory
    (range(181, 190), (58, 98, 62)),  # TL timber litter
    (range(201, 205), (136, 104, 74)),  # SB slash-blowdown
]
_SPECIAL = {
    0: (70, 70, 70),
    91: (96, 96, 102),  # urban / roads
    92: (236, 240, 246),  # snow / ice
    93: (196, 186, 128),  # agriculture
    98: (66, 108, 168),  # water
    99: (168, 158, 146),  # barren
}


def fuel_palette() -> np.ndarray:
    """256x3 uint8 lookup table from fuel model number to color."""
    lut = np.full((256, 3), 70, dtype=np.float32)
    for codes, color in _FAMILIES:
        n = len(codes)
        for k, code in enumerate(codes):
            shade = 1.08 - 0.16 * (k / max(n - 1, 1))  # heavier models a little darker
            lut[code] = np.clip(np.array(color) * shade, 0, 255)
    for code, color in _SPECIAL.items():
        lut[code] = color
    return lut.astype(np.uint8)


def hillshade(elevation: np.ndarray, cell_size: float, azimuth=315.0, altitude=40.0, z=1.5):
    """Lambertian hillshade in [0, 1]."""
    gy, gx = np.gradient(elevation.astype(np.float64) * z, cell_size)
    slope = np.arctan(np.hypot(gx, gy))
    aspect = np.arctan2(-gx, gy)
    az, alt = np.radians(360.0 - azimuth + 90.0), np.radians(altitude)
    shade = np.sin(alt) * np.cos(slope) + np.cos(alt) * np.sin(slope) * np.cos(az - aspect)
    return np.clip(shade, 0, 1)


def render_landscape(land: Landscape) -> np.ndarray:
    base = fuel_palette()[land.fuel].astype(np.float32)
    shade = hillshade(land.elevation, land.cell_size)
    return np.clip(base * (0.45 + 0.75 * shade)[..., None], 0, 255).astype(np.uint8)


_FIRE_RAMP = np.array(
    [(255, 250, 200), (255, 214, 90), (255, 140, 30), (220, 60, 20), (120, 24, 12)],
    dtype=np.float32,
)
_CHAR = np.array((44, 38, 36), dtype=np.float32)
_TREATMENT_COLORS = {1: (255, 236, 160), 2: (70, 160, 255), 3: (220, 40, 120), 4: (255, 255, 255)}


def render(
    sim: Simulation, *, background: np.ndarray | None = None, ember_minutes=45.0
) -> np.ndarray:
    """RGB uint8 image of the fire at the simulation's current time."""
    land = sim.landscape
    img = (render_landscape(land) if background is None else background).astype(np.float32)
    shade = hillshade(land.elevation, land.cell_size)[..., None]
    arrival = sim.arrival
    state = sim.burn_state
    age = sim.time - arrival  # minutes since ignition (negative/inf if unburned)

    burned = state == 2
    # Torched and crowned stands burn out blacker than surface fire leaves them.
    crown = sim.crown_state
    darken = np.where(crown == 2, 0.45, np.where(crown == 1, 0.7, 1.0))[..., None]
    char = _CHAR * (0.55 + 0.6 * shade) * darken
    img = np.where(burned[..., None], char, img)

    # Embers: recently burned out cells glow dull red, fading to char.
    ember = burned & (age < ember_minutes * 4)
    if ember.any():
        k = np.clip(age / (ember_minutes * 4), 0, 1)[..., None]
        glow = (1 - k) ** 2 * np.array((150, 40, 15), dtype=np.float32)
        img = np.where(ember[..., None], np.clip(char + glow, 0, 255), img)

    burning = state == 1
    if burning.any():
        # Flaming front: hottest just after ignition.
        k = np.clip(age / ember_minutes, 0, 1)
        idx = k * (len(_FIRE_RAMP) - 1)
        lo = np.floor(idx).astype(int).clip(0, len(_FIRE_RAMP) - 1)
        hi = (lo + 1).clip(0, len(_FIRE_RAMP) - 1)
        t = (idx - lo)[..., None]
        fire = _FIRE_RAMP[lo] * (1 - t) + _FIRE_RAMP[hi] * t
        img = np.where(burning[..., None], fire, img)

    treat = sim.treatment
    for kind, color in _TREATMENT_COLORS.items():
        mask = treat == kind
        if mask.any():
            img[mask] = color
    return np.clip(img, 0, 255).astype(np.uint8)


# Burn probability, low to high: orange through red to dark purple, so even the lowest
# probabilities stand apart from the yellow-green grass and shrub colors.
_PROBABILITY_RAMP = np.array(
    [(255, 150, 40), (232, 52, 30), (150, 0, 48), (70, 0, 70)], dtype=np.float32
)


def render_probability(land: Landscape, probability: np.ndarray) -> np.ndarray:
    """RGB uint8 image of a burn-probability grid (0 to 1) over the landscape: cells no
    member burned show the landscape, the rest blend in more strongly as it rises."""
    img = render_landscape(land).astype(np.float32)
    p = np.clip(np.nan_to_num(probability), 0, 1)
    idx = p * (len(_PROBABILITY_RAMP) - 1)
    lo = np.floor(idx).astype(int).clip(0, len(_PROBABILITY_RAMP) - 1)
    hi = (lo + 1).clip(0, len(_PROBABILITY_RAMP) - 1)
    t = (idx - lo)[..., None]
    color = _PROBABILITY_RAMP[lo] * (1 - t) + _PROBABILITY_RAMP[hi] * t
    alpha = np.where(p > 0, 0.7 + 0.25 * p, 0.0)[..., None]
    return np.clip(img * (1 - alpha) + color * alpha, 0, 255).astype(np.uint8)


def upscale(img: np.ndarray, scale: int) -> np.ndarray:
    return img if scale <= 1 else img.repeat(scale, axis=0).repeat(scale, axis=1)


def save_png(img: np.ndarray, path: str | Path, scale: int = 1) -> Path:
    from PIL import Image

    Image.fromarray(upscale(img, scale)).save(path)
    return Path(path)


def animate(
    sim: Simulation,
    path: str | Path,
    *,
    minutes: float,
    frame_minutes: float = 10.0,
    scale: int = 2,
    fps: int = 20,
) -> Path:
    """Advance ``sim`` by ``minutes`` and save an animated GIF or WebP of the run."""
    from PIL import Image

    if not frame_minutes > 0:
        raise ValueError(f"frame_minutes must be positive, got {frame_minutes}")
    background = render_landscape(sim.landscape)
    frames = [Image.fromarray(upscale(render(sim, background=background), scale))]
    t_end = sim.time + minutes
    while sim.time < t_end - 1e-9:
        sim.advance(min(frame_minutes, t_end - sim.time))
        frames.append(Image.fromarray(upscale(render(sim, background=background), scale)))
    path = Path(path)
    kwargs = (
        {"lossless": False, "quality": 85} if path.suffix.lower() == ".webp" else {"optimize": True}
    )
    frames[0].save(
        path, save_all=True, append_images=frames[1:], duration=int(1000 / fps), loop=0, **kwargs
    )
    return path
