# AGENTS.md: working in `simfire`
_Updated 2026-12-13. Read this before changing anything in this repo. Keep it short and current: if a rule here turns out to be wrong, fix the rule in the same change._

## What this repo is
SimFire v3 is a rewrite of MITRE's SimFire wildfire simulator (Apache-2.0), written by Cameron Hilton with Claude (Anthropic) as a coding agent. It pairs a Rust spread engine with Python bindings and a Python data pipeline. The legacy v2 Python/pygame code lives on `main`. The v3 work happens on the `v3` branch. [docs/design.md](docs/design.md) holds the design and its decisions, [docs/validation.md](docs/validation.md) the validation results, and [docs/roadmap.md](docs/roadmap.md) the open work. Read the relevant one before starting anything non-trivial, and update it when a decision or result changes. Code comments cite work items by ID (N1, N24...); [docs/design.md §4](docs/design.md#4-work-items) indexes them.

| Path | What lives there |
|---|---|
| `crates/simfire-core/` | Rust engine: fuels, Rothermel/Albini surface fire, crown fire, ember spotting, dead fuel moisture, terrain wind (WindNinja port), landscape, minimum-travel-time spread, procedural terrain |
| `crates/simfire-py/` | PyO3 bindings, built as `simfire._core` |
| `crates/simfire-wasm/` | C-ABI WebAssembly build of the engine for the browser viewer |
| `web/` | static browser viewer. `tools/build_web.sh` builds `web/simfire.wasm` (untracked build output); serve with `python3 -m http.server -d web 8765`. `web/gallery/` holds the checked-in scenario gallery (gzip bundles, ~4 MB budget) |
| `python/simfire/` | Python API, scenarios, units, CLI (`simfire fetch`, `run`, `replay`, `diagnose`, `rl-train`...), viz, `outputs.py`/`ensemble.py` (GIS outputs, burn probability), `replay.py` (historical fire replay and skill scores), `data/` (LANDFIRE, WFIGS perimeters, Open-Meteo weather, FIRMS, BurnMD, `fire_set.py`: the fit and held-out replay sets; never tune on the held-out set), `rl/` (Gymnasium/PettingZoo envs, baselines, PPO and behavior cloning) |
| `python/simfire/compat/` | `simfire.compat.v2`: SimFire v2's `Config`/`FireSimulation` interface on the v3 engine (guide: `docs/guide/migrating.md`) |
| `tests/` | pytest suite (Python side). `drift_suite.py` and `data/drift_reference.json` pin whole-fire results; `data/replay_post_2024/` and `data/replay_apple_acres_2025/` are checked-in replay fixtures; `data/v2_configs/` holds v2's example configs for the compat tests |
| `crates/simfire-core/tests/` | Rust integration tests, including BehavePlus parity |
| `tools/` | gate script, Stop hook, web build and smoke test, site build, gallery builder, fuel-table generator, behave and WindNinja oracles |
| `docs/` | `design.md`, `validation.md`, `roadmap.md`, and user guides in `guide/` (viewer, replay, RL, outputs, migrating from v2) |
| `mkdocs.yml`, `tools/mkdocs_hooks.py`, `tools/mkdocs_overrides/` | the docs site (MkDocs Material, `docs` dependency group). The hook renders README.md as the home page and ACKNOWLEDGMENTS.md, NOTICE and LICENSE as pages, and turns links to other repo files into GitHub links, so the Markdown stays written for GitHub. Built `--strict`: a broken link or anchor fails it |
| `.github/workflows/pages.yml`, `tools/build_site.sh` | GitHub Pages (https://cameronhilton.github.io/simfire/): the viewer at `/`, the docs at `/docs/`. The workflow runs `build_site.sh` (wasm, docs, `_site/`), smoke-tests `_site/` under `/simfire/`, and deploys on pushes to `v3`. `_site/` and `site/` are git-ignored |
| `.github/workflows/ci.yml`, `security.yml`, `.github/dependabot.yml` | CI (fmt, clippy, Rust tests, ruff with Bandit's S rules, pytest, wasm; torch tests in their own job), secret scanning (gitleaks; reviewed false positives in `.gitleaksignore`) and dependency advisories (osv-scanner on `Cargo.lock` and `uv.lock`), weekly Dependabot. Actions are pinned by SHA, scanner images by digest |
| `out/`, `logs/`, `target/` | scratch output, git-ignored. Never commit generated runs |

## Setup
```bash
git checkout v3               # a fresh clone lands on main, which is v2
uv sync --all-extras          # creates .venv and builds the Rust extension into it via maturin
tools/check.sh                # the gate; see below
```
- `--all-extras` includes the `train` extra, which pulls in PyTorch (large). To work without it:
  `uv sync --extra all` (data, viz, rl and compat), then `tools/check.sh --fast` and
  `uv run --no-sync pytest -m "not network" --ignore=tests/test_ppo.py`. Only `tests/test_ppo.py`
  needs torch; without it, it fails at collection, loudly. The full gate always runs
  `uv sync --all-extras` itself, so it installs torch.
- Rust tooling may not be on `PATH` (e.g. Homebrew's rustup installs its proxies outside it). `tools/check.sh` looks in the usual rustup locations on its own.
- `rust-toolchain.toml` pins the Rust release for the gate and CI (`rustup toolchain install` fetches it). Bump it on purpose, with the gate green on the new release: a floating `stable` once turned CI red when a new clippy lint arrived.
- Clippy or check on `simfire-py` outside maturin needs `PYO3_PYTHON=.venv/bin/python`. The gate sets it.
- After editing engine code the viewer uses, rerun `tools/build_web.sh` before judging anything in the browser. The page loads whatever `web/simfire.wasm` was last built.
- The site locally: `tools/build_site.sh`, then `python3 -m http.server -d _site 8800` (viewer at `/`, docs at `/docs/`), or `uv run --no-sync --with playwright python tools/web_smoke.py --site _site` to drive it under `/simfire/` as Pages serves it, docs links included. The viewer's Docs link only resolves in `_site/`, not in plain `web/`. Docs alone: `uv run --only-group docs mkdocs serve`.
- After editing Rust, rebuild with `uv sync --all-extras --reinstall-package simfire` (the full gate does this). Plain `uv sync` reuses the cached wheel while the version is unchanged, so Python would silently test a stale `_core`.

## The gate
```bash
tools/check.sh          # full gate: cargo fmt/clippy/test, ruff, extension build, pytest -m "not network"
tools/check.sh --fast   # Rust and ruff only, for quick iteration
tools/check.sh --web    # opt-in: also build the viewer and run tools/web_smoke.py (combine with --fast)
```
- The full gate takes a few minutes, mostly the drift suite (about 110 s of pytest as of 2026-12-09). Iterate with `--fast` or `uv run pytest tests/<file>`, then run the full gate once at the end.
- `--web` drives `web/` in headless Chromium (page loads, sim runs, no console errors). It needs Playwright, which is not a project dependency: the step runs it through `uv run --with playwright`, and a missing browser needs `uv run --no-sync --with playwright playwright install --only-shell chromium` once (about 210 MB, headless shell only; check `df -h ~` first). Run it after changing `web/` or the wasm engine.
- Run the full gate before calling a change done or committing it. The last line reads `GATE GREEN` or `GATE RED: <steps>`.
- A "green" claim quotes the real counts the gate prints (e.g. `rust tests: 8 passed, 0 failed`, pytest's summary line). An exit code alone doesn't count.
- If the gate is red on files you didn't touch, say so and leave them alone. Don't "fix" another agent's in-progress code to get your change through.
- The full gate reinstalls the extension into the shared `.venv`. While a long job (e.g. a training run) is using that venv, run `tools/check.sh --fast` instead and leave the full gate for after it finishes. Better: start long jobs (training, big ensembles) from their own worktree with its own `uv sync --all-extras`, so the main checkout's gate stays free.
- A Stop hook (`tools/stop_check.sh`) runs `cargo fmt --check` and ruff when Rust/Python files are dirty, and blocks a turn from ending once if they fail. It's a fast backstop, not the gate. If it flags another agent's files, leave them and say so. `.claude/settings.json` holds the hook, an allowlist of the gate's commands, and deny rules for force-push and publishing.
- A test that can't run must fail loudly. Don't skip, xfail or loosen an assertion to get green without saying so in the commit.

## Engineering rules
1. **Physics changes need evidence.** Any change to fire behavior (`surface.rs`, `fuel.rs`, spread math in `engine.rs`) keeps `crates/simfire-core/tests/behave_parity.rs` passing against its `behave_reference.csv`. If a change is meant to move results, explain why in the commit and add a test that pins the new behavior. The drift suite (`tests/test_drift.py`) pins whole-fire results, from the engine through the replay pipeline. If a change is meant to move them, regenerate with `uv run python tests/drift_suite.py --update`, and say in the commit what moved and why. Never regenerate just to get green.
2. **Generated files are generated.** `crates/simfire-core/src/fuel_table.rs` comes from `tools/gen_fuel_table.py`; `behave_reference.csv`, `crown_reference.csv`, `spot_reference.csv` and `spot_terrain_reference.csv` (in `crates/simfire-core/tests/data/`) come from `tools/behave_oracle/` (see its README); `crates/simfire-core/tests/data/windninja/*.txt` come from `tools/windninja_oracle/` (Docker build plus `make_cases.py`); the replay fixtures `tests/data/replay_post_2024/` and `tests/data/replay_apple_acres_2025/` come from `tests/drift_suite.py --make-fixtures` and `--make-fit-fixture`; the README media in `docs/media/` come from `tools/readme_media.py`; `tests/data/drift_reference.json` comes from `tests/drift_suite.py --update`, `crates/simfire-core/tests/data/dry_weather_pin.bin` comes from `SIMFIRE_UPDATE_DRY_PIN=1 cargo test --release -p simfire-core --test moisture dry_weather` (that run rewrites the file and then fails on purpose; rerun without the variable. Same "say what moved" rule as the drift suite), and `web/gallery/` comes from `tools/build_gallery.py` (manifest: `GALLERY` in `python/simfire/gallery.py`). Change the generator and regenerate. Never hand-edit the output.
3. **Units:** the engine uses SI (meters, minutes, m/s wind) at its boundaries. Imperial units appear only inside the Rothermel math, with named conversion constants. Python callers convert with `simfire.units` (`mph()`, `kmh()`).
4. **Determinism:** a run is reproducible from (scenario, seed, actions). Don't add unseeded randomness, wall-clock time or iteration-order dependence (e.g. `HashMap` iteration) to the engine.
5. **Network stays out of the default suite.** Tests that hit external services carry `@pytest.mark.network`; `tests/conftest.py` blocks connections to other hosts in every unmarked test. Real-data runs use cached scenario bundles.
6. **Never commit secrets or personal data.** The LANDFIRE client reads its email from `SIMFIRE_LANDFIRE_EMAIL`, and the FIRMS client its key from `SIMFIRE_FIRMS_KEY`, or both from `~/.config/simfire/config.toml`. Never write an address, a key or a path from your own machine into code, tests, fixtures or docs.
7. **Attribution:** keep the MITRE copyright notice, `LICENSE`, `NOTICE`, `ACKNOWLEDGMENTS.md` and the original SimFire entry in `CITATION.cff` intact, and keep the upstream author credits in the README. Public behavior ported from v2 should say so. Code ported from another project (e.g. `behave`) names it in the file header and in `ACKNOWLEDGMENTS.md`.
8. **Don't hard-code engine internals in docs** (stencil size, the `Treatment` variants and so on). They are still moving. Point at the source file instead.

## Git and approvals
- Work on `v3` or on a branch cut from it. Never commit to `main` directly.
- Small, single-topic commits that state the topic in the first line. Stage by explicit path. Never use `git add -A` or `commit -a` when anyone else's changes are in the tree.
- **The maintainers' call, not the agent's:** pushing, opening PRs, publishing to PyPI or crates.io, changing repo visibility, and anything sent to an outside service on the user's behalf (including emailing MITRE). Agents draft and verify; the maintainers decide what leaves the machine. Never force-push.
- Verify outcomes directly (re-run the test, open the output file). Don't trust a tool's success message.

## When more than one agent works here
Usually one agent works in a checkout at a time. When several run at once:
- **Look before you start.** Run `git status` and `git log --since="2 hours ago"`. A dirty tree you didn't create belongs to someone else: don't edit, stage, stash or revert those files.
- **One worktree per concurrent agent.** Each agent that changes code works in its own git worktree on its own branch (`git worktree add ../simfire-<name> -b <name> v3`, or your tool's built-in agent worktrees, e.g. Claude Code's `.claude/worktrees/`, which is git-ignored) and runs `uv sync --all-extras` there before the full gate. Sharing one checkout means sharing one `.venv` and one `_core` build. Whoever launched an agent reviews and merges its branch.
- **Announce what you take and what you land.** If agents can message each other, say which paths you will edit before you start, and give the landed SHA (from `git rev-parse --short HEAD`, never typed by hand) when you finish.
- **Reviews read a committed SHA.** A reviewer reads a committed head, not a live working tree, and cites that SHA. Hand reviews to a separate agent that didn't write the code.
