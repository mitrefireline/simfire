from typing import Any

import numpy as np
import numpy.typing as npt

__version__: str

class Moisture:
    def __init__(
        self,
        dead_1h: float = 0.06,
        dead_10h: float = 0.07,
        dead_100h: float = 0.08,
        live_herb: float = 0.6,
        live_woody: float = 0.9,
    ) -> None: ...
    @staticmethod
    def very_dry() -> Moisture: ...
    @staticmethod
    def dry() -> Moisture: ...
    @staticmethod
    def moderate() -> Moisture: ...
    @staticmethod
    def wet() -> Moisture: ...
    dead_1h: float
    dead_10h: float
    dead_100h: float
    live_herb: float
    live_woody: float

class Landscape:
    def __init__(
        self,
        fuel: npt.NDArray[np.uint8],
        elevation: npt.NDArray[np.float32],
        cell_size: float,
        canopy_cover: npt.NDArray[np.float32] | None = None,
        canopy_height: npt.NDArray[np.float32] | None = None,
        canopy_base_height: npt.NDArray[np.float32] | None = None,
        canopy_bulk_density: npt.NDArray[np.float32] | None = None,
    ) -> None: ...
    @staticmethod
    def procedural(
        width: int = 256,
        height: int = 256,
        *,
        cell_size: float = 30.0,
        seed: int = 0,
        relief: float = 600.0,
        base_elevation: float = 500.0,
        feature_scale: float = 4000.0,
        road: bool = True,
    ) -> Landscape: ...
    width: int
    height: int
    shape: tuple[int, int]
    cell_size: float
    fuel: npt.NDArray[np.uint8]
    elevation: npt.NDArray[np.float32]
    canopy_cover: npt.NDArray[np.float32]
    canopy_height: npt.NDArray[np.float32]
    canopy_base_height: npt.NDArray[np.float32]
    canopy_bulk_density: npt.NDArray[np.float32]
    slope: npt.NDArray[np.float32]
    aspect: npt.NDArray[np.float32]

WindGrid = tuple[npt.NDArray[np.float32], npt.NDArray[np.float32]]
# Daily cycle: (temp_min °C, temp_max °C, rh_min %, rh_max %).
Diurnal = tuple[float, float, float, float]

class Simulation:
    def __init__(
        self,
        landscape: Landscape,
        *,
        wind_speed: float = 0.0,
        wind_from: float = 0.0,
        moisture: Moisture | None = None,
        air_temperature: float = 25.0,
        relative_humidity: float = 20.0,
        cloud_cover: float = 0.0,
        diurnal: Diurnal | None = None,
        foliar_moisture: float = 1.0,
        precipitation: float = 0.0,  # rain rate, mm/h (wets fuels with moisture_model)
        wind_grid: WindGrid | None = None,
        wind_limit: bool = False,
        wetline_factor: float = 0.25,
        retardant_factor: float = 0.1,
        wetline_duration: float = ...,  # minutes; default inf (never dries out)
        retardant_duration: float = ...,  # minutes; default inf (never wears off)
        handline_width: float = 1.0,
        dozer_width: float = 4.0,
        road_width: float = 8.0,
        breach_factor: float = 1.5,
        crown_fire: bool = True,
        spotting: bool = True,
        seed: int = 0,  # u64; the wasm build takes u32 (same run below 2**32)
        ember_rate: float = 0.005,
        ember_spread_deg: float = 10.0,
        spot_delay: float = 5.0,
        acceleration: float = 0.115,
        moisture_model: bool = False,
        latitude: float = 37.0,
        day_of_year: float = 196.0,
        start_hour: float = 13.0,
        moisture_step: float = 60.0,
        spot_terrain: bool = False,
        spot_terrain_half_length: float = 1000.0,  # m, upwind and downwind
        torching_tree_spotting: bool = False,
        torching_species: str = "ponderosa_pine",  # behave species, snake_case
        torching_dbh: float = 0.3,  # m
        torching_trees: int = 5,
        # Multiplier on the surface spread rate by fuel model number (finite, > 0; a number
        # not in the fuel table is refused); fuel models not listed keep 1.0, the plain
        # model. A calibration knob (simfire.refit, N27).
        ros_adjustment: dict[int, float] | None = None,
    ) -> None: ...
    def ignite(self, x: int, y: int) -> bool: ...
    def advance(self, minutes: float) -> None: ...
    def set_weather(
        self,
        *,
        wind_speed: float,
        wind_from: float,
        moisture: Moisture | None = None,
        air_temperature: float = 25.0,
        relative_humidity: float = 20.0,
        cloud_cover: float = 0.0,
        diurnal: Diurnal | None = None,
        foliar_moisture: float = 1.0,
        precipitation: float = 0.0,  # rain rate, mm/h (wets fuels with moisture_model)
        wind_grid: WindGrid | None = None,
    ) -> None: ...
    def schedule_weather(
        self,
        at: float,
        *,
        wind_speed: float,
        wind_from: float,
        moisture: Moisture | None = None,
        air_temperature: float = 25.0,
        relative_humidity: float = 20.0,
        cloud_cover: float = 0.0,
        diurnal: Diurnal | None = None,
        foliar_moisture: float = 1.0,
        precipitation: float = 0.0,  # rain rate, mm/h (wets fuels with moisture_model)
        wind_grid: WindGrid | None = None,
    ) -> None: ...
    def apply_treatment(self, cells: list[tuple[int, int]], kind: str) -> None: ...
    def copy(self) -> Simulation: ...
    def dead_moisture(self, size_class: int = 0) -> npt.NDArray[np.float32]: ...
    def moisture_state(self) -> dict[str, Any] | None: ...
    def resume_moisture(
        self,
        *,
        time: float,
        updated: float,
        next_update: float,
        rain_start: float | None,
        dead: npt.NDArray[np.float32],
    ) -> None: ...
    landscape: Landscape
    time: float
    burned_cells: int
    burned_area_ha: float
    embers_launched: int
    spot_fires: int
    is_extinguished: bool
    arrival: npt.NDArray[np.float32]  # minutes, inf if unburned; float32 here, f64 in wasm
    burn_state: npt.NDArray[np.uint8]
    flame_length: npt.NDArray[np.float32]
    fireline_intensity: npt.NDArray[np.float32]
    crown_state: npt.NDArray[np.uint8]
    treatment: npt.NDArray[np.uint8]
    rate_of_spread: npt.NDArray[np.float32]

class TerrainWind:
    def __init__(
        self,
        landscape: Landscape,
        *,
        latitude: float = 37.0,
        mesh_resolution: float | None = None,
        vegetation: str = "grass",
        input_height: float = 6.096,
        output_height: float = 6.096,
        layers: int = 20,
        tolerance: float = 0.1,
    ) -> None: ...
    def solve(
        self, speed: float, wind_from: float
    ) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.float32]]: ...
    mesh_shape: tuple[int, int, int]
    mesh_resolution: float

# Keys: number, code, name, burnable, dynamic, depth_ft, mx_dead, load_1h, load_10h,
# load_100h, load_herb, load_woody (lb/ft^2), sav_1h, sav_herb, sav_woody (ft^2/ft^3),
# heat_dead, heat_live (BTU/lb).
def fuel_models() -> list[dict[str, Any]]: ...
