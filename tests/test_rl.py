"""The RL environments: API conformance, determinism, reward accounting and baselines."""

import numpy as np
from gymnasium.utils.env_checker import check_env
from pettingzoo.test import parallel_api_test
from simfire.rl import (
    FireEnv,
    FireParallelEnv,
    FireTask,
    NoAction,
    PerimeterPolicy,
    RandomPolicy,
    TaskConfig,
    evaluate,
)


def test_gymnasium_api():
    check_env(FireEnv(size=32), skip_render_check=True)


def test_pettingzoo_api():
    parallel_api_test(FireParallelEnv(size=32, n_agents=2), num_cycles=40)


def test_reset_seed_is_reproducible():
    def rollout():
        env = FireEnv(size=40)
        obs, _ = env.reset(seed=11)
        rng = np.random.default_rng(3)
        trace = [obs["grid"].copy()]
        for _ in range(30):
            obs, r, term, trunc, _ = env.step(rng.integers([9, 2]))
            trace.append(obs["grid"].copy())
            trace.append(np.float32(r))
            if term or trunc:
                break
        return trace

    a, b = rollout(), rollout()
    assert len(a) == len(b)
    assert all(np.array_equal(x, y) for x, y in zip(a, b, strict=True))


def test_rewards_add_up_to_area_saved_at_the_horizon():
    # Both reward modes sum to the baseline's final area minus the real run's final area,
    # including when the fire is contained early (the baseline keeps burning).
    totals = []
    for mode in ("forecast", "saved"):
        task = FireTask(TaskConfig(size=48, reward=mode))
        task.reset(seed=4)
        policy = PerimeterPolicy()
        total, info = 0.0, {}
        for _ in range(task.config.max_steps):
            r, term, trunc, info = task.step(policy.act(task))
            total += r
            if term or trunc:
                break
        assert info["burned_over"] == 0
        assert np.isclose(total, info["baseline_final_ha"] - info["forecast_burned_ha"])
        assert np.isclose(total, info["saved_ha"])
        assert total > 0 and info["line_cells"] > 0
        totals.append(total)
    assert np.isclose(*totals)


def test_diagonal_digging_builds_connected_line():
    task = FireTask(TaskConfig(size=48, preburn_minutes=1))
    task.reset(seed=1)
    task.positions[0] = (5, 5)
    # Move southeast while digging: line goes east first, then south.
    for move in (3, 4, 3, 4):
        task.step(np.array([[move, 1]]))
    line = np.argwhere(task.sim.treatment > 0)
    cells = {(int(x), int(y)) for y, x in line}
    assert {(6, 5), (6, 6), (7, 6), (7, 7)} <= cells


def test_standing_in_front_of_the_fire_is_a_burnover():
    results = evaluate(NoAction(), TaskConfig(size=48), seeds=range(6))
    assert any(r["burned_over"] for r in results)
    for r in results:
        if r["burned_over"]:
            assert r["return"] <= -TaskConfig().burnover_penalty


def test_direct_attack_beats_random():
    cfg = TaskConfig(size=48)
    seeds = range(6)
    attack = np.mean([r["return"] for r in evaluate(PerimeterPolicy(), cfg, seeds)])
    random = np.mean([r["return"] for r in evaluate(RandomPolicy(0), cfg, seeds)])
    assert attack > random + 10, (attack, random)


def test_safety_shield_blocks_moves_into_flames():
    task = FireTask(TaskConfig(size=48, preburn_minutes=60))
    task.reset(seed=2)
    ys, xs = np.nonzero(task.sim.burn_state == 1)
    # Stand just east of a flaming cell: moving west (index 6) must be blocked.
    k = int(np.argmax(xs))
    task.positions[0] = (xs[k] + 1, ys[k])
    ok = task.safe_moves(0)
    assert not ok[6] and ok[8]


def _grass_task(resource: str = "crew") -> FireTask:
    """A task whose fire is swapped for a fast, wind-driven short-grass run (~100 m/min)
    heading east along row 16 of a flat 32² map."""
    from simfire._core import Landscape, Moisture, Simulation

    task = FireTask(TaskConfig(size=32, resource=resource))
    task.reset(seed=0)
    n = 32
    land = Landscape(np.full((n, n), 1, np.uint8), np.zeros((n, n), np.float32), 30.0)
    sim = Simulation(
        land, wind_speed=10.0, wind_from=270.0, moisture=Moisture.very_dry(), spotting=False
    )
    sim.ignite(2, 16)
    sim.advance(3.0)
    task.sim = sim
    return task


def test_a_front_that_passes_within_one_step_is_a_burnover():
    # N7: a front that crosses a resource within one step. With a 6-minute crew step the
    # front crosses the resource's cell and burns out before the step ends, so the cell is
    # already black at the end of it.
    task = _grass_task("crew")
    head = int(np.nonzero(np.isfinite(task.sim.arrival[16]))[0].max())
    task.positions[0] = (head + 3, 16)
    assert task.sim.burn_state[16, head + 3] == 0
    _, terminated, _, info = task.step(np.array([[8, 0]]))  # stand still
    x, y = task.positions[0]
    assert task.sim.burn_state[y, x] == 2, "the front burned out within the step"
    assert info["burned_over"] == 1 and terminated and not task.alive[0]


def test_walking_across_the_flame_band_is_a_burnover():
    task = _grass_task("dozer")
    sim = task.sim
    sim.advance(10.0)  # the head has run off the map; the flanks still flame
    ys, xs = np.nonzero(sim.burn_state == 1)
    assert len(xs), "need a flaming cell"
    k = int(np.argmin(xs))
    x, y = int(xs[k]), int(ys[k])
    # Start west of the band, outside the fire, and walk east straight through it.
    task.positions[0] = (x - 1, y)
    assert sim.burn_state[y, x - 1] == 0
    _, _, _, info = task.step(np.array([[2, 0]]))
    assert info["burned_over"] == 1


def test_the_black_is_safe():
    task = _grass_task("crew")
    task.sim.advance(120.0)
    burned = np.argwhere(task.sim.burn_state == 2)
    y, x = burned[len(burned) // 2]
    task.positions[0] = (x, y)
    _, _, _, info = task.step(np.array([[8, 0]]))
    assert info["burned_over"] == 0 and task.alive[0]


def test_the_horizon_is_terminal_and_the_last_step_is_clamped():
    # N10: the horizon is terminal and a partial last step is clamped. 100 minutes of crew
    # steps (6 min) is 16 2/3 steps: the 17th is clamped so the run stops at the horizon,
    # where the baseline stops.
    cfg = TaskConfig(size=32, resource="crew", preburn_minutes=20, horizon_minutes=120)
    assert cfg.max_steps == 17
    env = FireEnv(config=cfg)
    obs, _ = env.reset(seed=0)
    assert obs["progress"][0] == 0.0
    task = env.task
    for k in range(cfg.max_steps):
        task.positions[0] = (0, 0)  # a corner the fire doesn't reach in this episode
        obs, _, terminated, truncated, info = env.step(np.array([8, 0]))
        assert not truncated
        assert terminated == (k == cfg.max_steps - 1), k
    assert task.sim.time == cfg.horizon_minutes and info["burned_over"] == 0
    assert obs["progress"][0] == 1.0
    # Measured against the baseline at the horizon, not past it.
    assert info["baseline_burned_ha"] == info["baseline_final_ha"]


def _reachable_from_edge(blocked: np.ndarray, reach: int) -> np.ndarray:
    """Cells reachable from the map edge by stencil moves of up to ``reach`` that never land
    on a blocked cell."""
    from collections import deque

    h, w = blocked.shape
    seen = np.zeros_like(blocked)
    q = deque()
    for y in range(h):
        for x in range(w):
            if (y in (0, h - 1) or x in (0, w - 1)) and not blocked[y, x]:
                seen[y, x] = True
                q.append((x, y))
    while q:
        x, y = q.popleft()
        for dy in range(-reach, reach + 1):
            for dx in range(-reach, reach + 1):
                nx, ny = x + dx, y + dy
                if 0 <= nx < w and 0 <= ny < h and not blocked[ny, nx] and not seen[ny, nx]:
                    seen[ny, nx] = True
                    q.append((nx, ny))
    return seen


def test_min_cut_lines_are_breach_proof():
    # N10: min-cut lines must be thick enough to hold. No stencil move (reach 2) can jump
    # the default plan, while the old 8-neighbor plan (reach 1) is one cell thick and a
    # 2-cell jump clears it.
    from simfire.rl.mincut import min_cut_line

    n = 24
    arrival = np.full((n, n), np.inf)
    arrival[10:14, 9:15] = 0.0
    burnable = np.ones((n, n), bool)
    none = np.zeros((n, n), bool)
    thin = min_cut_line(arrival, burnable, none, 1.0, reach=1)
    thick = min_cut_line(arrival, burnable, none, 1.0)
    inside = arrival < 1.0
    for cut, leaks in ((thin, True), (thick, False)):
        outside = _reachable_from_edge(cut, reach=2)
        assert (outside & inside).any() == leaks
        assert not _reachable_from_edge(cut, reach=1)[inside].any()
    assert thick.sum() > thin.sum()


def test_min_cut_does_not_trust_a_one_cell_strip_of_unburnable_cells():
    # N10: a ring of zero-rate (or rock) cells one cell wide used to be a free
    # containment line; knight moves cross it, so the plan must add line.
    from simfire.rl.mincut import min_cut_line

    n = 24
    arrival = np.full((n, n), np.inf)
    arrival[11:13, 11:13] = 0.0
    burnable = np.ones((n, n), bool)
    burnable[8:16, 8:16] = False
    burnable[9:15, 9:15] = True  # a one-cell ring of unburnable cells around the fire
    none = np.zeros((n, n), bool)
    assert not min_cut_line(arrival, burnable, none, 1.0, reach=1).any()
    cut = min_cut_line(arrival, burnable, none, 1.0)
    assert cut.any()
    blocked = cut | ~burnable
    assert not _reachable_from_edge(blocked, reach=2)[arrival < 1.0].any()


def test_a_planned_line_holds_in_the_engine():
    # End to end: plan around a wind-driven brush fire, build the line as hand line (the
    # easiest to breach), and burn to the end. The fire stays inside the line.
    from simfire._core import Landscape, Moisture, Simulation
    from simfire.rl.mincut import min_cut_line

    n = 40
    land = Landscape(np.full((n, n), 4, np.uint8), np.zeros((n, n), np.float32), 30.0)

    def fire():
        sim = Simulation(
            land, wind_speed=4.0, wind_from=270.0, moisture=Moisture.dry(), spotting=False
        )
        sim.ignite(12, 20)
        sim.advance(5.0)
        return sim

    sim = fire()
    forecast = sim.copy()
    forecast.advance(600.0)
    burnable = sim.rate_of_spread > 0
    held = {}
    for reach in (1, 2):
        cut = min_cut_line(forecast.arrival, burnable, sim.treatment > 0, 25.0, reach)
        assert cut is not None and cut.any()
        run = fire()
        run.apply_treatment([(int(x), int(y)) for y, x in np.argwhere(cut)], "handline")
        run.advance(600.0)
        outside = _reachable_from_edge(cut, reach=1)
        held[reach] = not (np.isfinite(run.arrival) & outside).any()
    assert held[2], "the breach-proof line leaked"
    assert not held[1], "the one-cell line should be breached by these flames"
