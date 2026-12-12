import numpy as np
import PIL  # noqa: F401  (the viz extra is required; fail loudly, never skip)
from simfire import Landscape, Simulation, viz


def test_render_and_animate(tmp_path):
    land = Landscape.procedural(48, 40, seed=1)
    sim = Simulation(land, wind_speed=5, wind_from=270)
    sim.ignite(20, 20)
    sim.apply_treatment([(40, y) for y in range(40)], "dozer")
    sim.advance(30)
    img = viz.render(sim)
    assert img.shape == (40, 48, 3) and img.dtype == np.uint8
    assert (img[:, 40] == 255).all()  # dozer line drawn in white
    out = viz.animate(sim, tmp_path / "fire.gif", minutes=30, frame_minutes=10, scale=2)
    assert out.stat().st_size > 0
