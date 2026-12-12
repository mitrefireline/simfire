# Reinforcement learning

_Part of the [SimFire v3 docs](../../README.md#documentation)._

`simfire.rl` has a Gymnasium environment (one resource) and a PettingZoo parallel
environment (several resources, shared reward). They replace SimHarness
([migration guide](migrating.md#part-2-from-simharness)). Each step, a crew
or dozer moves or builds line at its production rate while the fire advances. The reward is
the hectares saved compared with the same fire and no action, and a burnover ends the
episode with a penalty. A resource is burned over if it walks into flames, or if the fire
reaches any cell on its path during the step (a fast front can cross and burn out within
one step). The fixed horizon ends an episode with `terminated=True`. Observations are fire,
line, spread rate, terrain and resource channels, plus the wind and the fraction of the
episode elapsed.

```python
from simfire.rl import FireEnv
env = FireEnv(size=64, resource="dozer")     # ~7,000 steps/s at 64²
obs, info = env.reset(seed=0)
obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
```

The reward is credited when line is built: it is the drop in the forecast final burned area
(the task runs the fire to the horizon after each build). An episode's return is the
hectares saved at the horizon, compared with no action.

`simfire rl-baselines` scores the classical baselines that a learned policy has to beat,
and `simfire rl-train` trains PPO (on Apple GPUs via MPS; needs the `train` extra). Over 30
episodes on 64² cells (burnovers: episodes out of 30, 1 dozer / 3 crews):

| Policy | 1 dozer: saved (ha) | 3 crews: saved (ha) | Burnovers |
|---|---|---|---|
| none (stand still) | 0.0 | 0.0 | 22 / 28 |
| random | 1.6 | 1.0 | 25 / 30 |
| direct attack (line 2 cells outside the edge) | 89.6 | 27.9 | 0 / 0 |
| forecast contour | 29.5 | 12.9 | 0 / 5 |
| min cut + replanning (MPC) | 89.5 | 32.2 | 0 / 0 |

The min-cut planner plans lines about two cells thick, so that no move of the engine's
spread stencil can jump them. It rarely finds one it can finish in time and otherwise falls
back to direct attack, so the two score about the same.

`simfire rl-train` follows a standard recipe:

1. Behavior-clone the direct-attack planner.
2. Run DAgger rounds.
3. Fine-tune with PPO, using GAE, KL early stopping, and a safety shield that masks moves into flames.

The network is a small IMPALA-style residual CNN with GroupNorm, SiLU and coordinate channels. It looks at two egocentric views of the map: one at full resolution and one coarse view that shows the whole fire.

During training, the greedy policy is scored on held-out validation seeds. The best checkpoint is saved as `<out>.best.pt`, and all statistics go to TensorBoard (`tensorboard --logdir logs/tb`).

`simfire rl-bench` grades checkpoints on fixed tracks and test seeds. It reports the interquartile mean (IQM) of hectares saved with a 95% bootstrap CI, the burnover rate, a score normalized so that random play is 0 and the best planner is 1 (Agarwal et al. 2021) with its CI, and the difference from direct attack with a CI paired by episode. A policy can be several training runs, pooled with `--checkpoint NAME='runs/*.best.pt'`: the bootstrap then resamples runs as well as episodes, so the CIs cover run-to-run variance. GPU/MPS training is not bitwise reproducible, so train several seeds and pool them. Checkpoints record the device they were trained on.

Baselines on the 40 held-out test seeds (2026-12-10):

| Track | Random | Direct attack | Min cut (MPC) |
|---|---|---|---|
| 1 dozer, 64² | 1.2, 90% burnovers | 71.6 [50.0, 94.8], 0% | 71.5, 0% |
| 3 crews, 64² | 0.8, 98% | 15.6 [13.1, 18.9], 2% | 15.6, 2% |
| 1 dozer, 96² | 1.1, 80% | 73.0 [46.5, 107.3], 0% | 73.0, 0% |

The ResNet policy below is **three training runs** (seeds 0, 1 and 2) on the current engine, pooled by `rl-bench`, so its CIs cover run-to-run variance as well as episode noise (N11). It was trained on the 1-dozer, 64² track only. Each cell is the IQM of ha saved [95% CI], the normalized score [95% CI], and the burnover rate. "vs DA" is the IQM minus direct attack's, with a CI paired by episode:

| Track | Direct attack | ResNet, DAgger only (3 runs) | ResNet, DAgger + PPO (3 runs) | vs DA [paired 95% CI] |
|---|---|---|---|---|
| 1 dozer, 64² (trained) | 71.6 [50.0, 94.8], 0% | 28.7 [17.5, 44.8], 0.39 [0.25, 0.56], 1% | **75.2** [55.0, 93.3], **1.05** [0.82, 1.35], 2% | +3.6 [−14.3, +19.4] |
| 3 crews, 64² | 15.6 [13.1, 18.9], 2% | 8.9 [6.1, 12.0], 0.55 [0.38, 0.73], 25% | **14.4** [11.9, 17.6], **0.91** [0.72, 1.14], 8% | −1.3 [−4.6, +1.9] |
| 1 dozer, 96² (larger map) | 73.0 [46.5, 107.3], 0% | 30.6 [18.9, 45.6], 0.41 [0.24, 0.64], 1% | **79.0** [60.9, 100.5], **1.08** [0.75, 1.58], 1% | +6.0 [−24.8, +29.1] |

The pooled policy matches direct attack on all three tracks: every paired CI contains zero, and the normalized score's lower bound is 0.72 or more. It burns over more often than the planner it was cloned from on crews (8% against 2%). The runs differ: normalized scores by seed are 1.17, 1.08 and 0.90 on the trained track, 0.99, 0.96 and 0.79 with crews (seed 2 burns over in 18% of crew episodes and is the only run whose paired CI against direct attack excludes zero, −3.1 [−6.4, −0.2]), and 1.04, 1.10 and 1.12 on the larger map. The earlier single run (trained before the N7 and N8 fixes, re-scored on the current engine) scored 0.99, 1.02 and 1.00, inside the pooled CIs. The older three-layer CNN (DAgger + PPO, one run, pre-N7/N8) scored 0.76, 0.71 and 0.71.

Recipe: `simfire rl-train --seed K --lr 1e-4 --entropy 0.003` (defaults otherwise: BC + 4 DAgger rounds from direct attack on 250 demo episodes, then 1M PPO steps with 16 envs and KL early stopping; `rl-bench` scores the `.best.pt` validation checkpoint). The ResNet trains at about 650 steps/s on an M4 Pro, versus 370 for the old network; a run (imitation plus PPO) on an idle machine should take roughly 45 minutes (an estimate, not timed). The three runs here shared the machine with each other and other jobs and took 49 to 70 minutes each.

## Hardware and scaling

All training runs so far used an Apple Silicon Mac (MPS). `--device auto` picks MPS, then
CUDA, then CPU (`pick_device` in `python/simfire/rl/ppo.py`). CUDA should work but has not been
run, and Windows is untested. Checkpoints load onto the CPU first, so a checkpoint from any
device loads anywhere.

`simfire rl-train` is a single-process trainer: it steps its environments one after another in
one Python process and runs the network on one device, with no multi-GPU support. The engine
isn't the limit (env stepping is under 10% of training time); the network passes are. The
bindings release the GIL while the engine runs, so separate simulations can run on separate
threads, but the trainer doesn't use that yet.

Planned: a batched or multi-process vector environment, multi-GPU training through PyTorch DDP
or a trainer library, and mixed precision. Details and the tested-platform table are in the
[roadmap](../roadmap.md#hardware-and-scaling).
