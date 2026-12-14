"""SimFire: fast wildfire spread simulation.

>>> import simfire
>>> land = simfire.Landscape.procedural(256, 256, seed=1)
>>> sim = simfire.Simulation(land, wind_speed=simfire.mph(15), wind_from=250)
>>> sim.ignite(80, 128)
True
>>> sim.advance(6 * 60)   # six hours
>>> sim.burned_area_ha > 0
True
"""

from simfire import viz as viz
from simfire._core import Landscape, Moisture, Simulation, __version__, fuel_models
from simfire.scenario import Scenario
from simfire.units import kmh, mph

__all__ = [
    "Landscape",
    "Moisture",
    "Scenario",
    "Simulation",
    "__version__",
    "fuel_models",
    "kmh",
    "mph",
]
