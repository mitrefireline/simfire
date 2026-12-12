"""PPO and imitation learning for :class:`~simfire.rl.task.FireTask` (needs the ``train`` extra).

**Observation.** Each resource sees an egocentric window at more than one scale: a fine view
(one cell per pixel) and a coarse one (``4 x 4`` cells per pixel) that shows the whole fire on
the default maps. Moves are local, so a view centered on the resource generalizes across
positions and map sizes far better than the whole grid. A small vector carries the wind and
the fraction of the episode elapsed. Every resource in a task is a sample of one shared
policy (parameter sharing), so multi-resource tasks train the same way.

**Network.** An IMPALA-style residual CNN (Espeholt et al. 2018) with pre-activation blocks,
GroupNorm and SiLU, plus CoordConv position channels (Liu et al. 2018). Policy heads are
initialized near uniform, following Andrychowicz et al. (2021), "What Matters in On-Policy RL".
The original three-layer CNN is kept as ``arch="cnn"`` so older checkpoints still load.

**Recipe.** Behavior cloning of a planner, then DAgger rounds (Ross et al. 2011), then PPO
fine-tuning (Schulman et al. 2017) with GAE, a safety shield that masks moves into flames,
and early stopping on approximate KL. During training the greedy policy is scored on
:data:`~simfire.rl.bench.VALIDATION_SEEDS` and the best checkpoint is kept. Statistics go to
TensorBoard with ``logdir``.

**Reproducibility.** A run is seeded (``PPOConfig.seed``): on CPU the same seed, machine and
torch version give the same weights. On GPU or MPS training is **not** bitwise reproducible:
their kernels use nondeterministic reductions, so two runs with the same seed drift apart.
Checkpoints record the device actually used (``"device"``, after ``auto`` is resolved) and
the torch version, so a result can be traced to how it was trained. Report several seeds
(``simfire rl-bench`` pools them), not one run.

Train with ``simfire rl-train`` and grade with ``simfire rl-bench``.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
from torch import nn

from simfire.rl.task import N_MOVES, FireTask, TaskConfig

WINDOW = 33  # egocentric view, pixels (odd)
N_SCALARS = 4  # wind (east, south, speed / 10 m/s) and the fraction of the episode elapsed


# ---- observation ---------------------------------------------------------------------


def _crop(grid: np.ndarray, x: int, y: int, window: int, zoom: int) -> np.ndarray:
    """(c + 1, window, window) crop around (x, y), each pixel the mean of ``zoom x zoom``
    cells. The extra channel marks cells outside the map. (x, y) falls in the center pixel."""
    c, n, _ = grid.shape
    span = window * zoom
    x0 = x - (window // 2) * zoom - zoom // 2
    y0 = y - (window // 2) * zoom - zoom // 2
    out = np.zeros((c + 1, span, span), np.float32)
    out[c] = 1.0
    sx0, sy0 = max(0, x0), max(0, y0)
    sx1, sy1 = min(n, x0 + span), min(n, y0 + span)
    if sx1 > sx0 and sy1 > sy0:
        out[:c, sy0 - y0 : sy1 - y0, sx0 - x0 : sx1 - x0] = grid[:, sy0:sy1, sx0:sx1]
        out[c, sy0 - y0 : sy1 - y0, sx0 - x0 : sx1 - x0] = 0.0
    if zoom > 1:
        out = out.reshape(c + 1, window, zoom, window, zoom).mean((2, 4))
    return out


def egocentric(
    task: FireTask, agent: int, window: int = WINDOW, zooms: tuple[int, ...] = (1,)
) -> np.ndarray:
    """(len(zooms) * (channels + 1), window, window) views centered on ``agent``."""
    grid = task.observation(agent)
    x, y = task.positions[agent]
    return np.concatenate([_crop(grid, int(x), int(y), window, z) for z in zooms])


def scalars(task: FireTask) -> np.ndarray:
    # Elapsed time, not steps: equal to steps / max_steps unless the last step is clamped.
    return np.append(task.wind_vector(), np.float32(task.progress())).astype(np.float32)


def features(task: FireTask, zooms: tuple[int, ...] = (1,)) -> tuple[np.ndarray, np.ndarray]:
    """Per-resource (views, scalars) for the task's current state."""
    views = np.stack([egocentric(task, i, zooms=zooms) for i in range(task.config.n_agents)])
    s = np.repeat(scalars(task)[None], task.config.n_agents, 0)
    return views, s


def move_masks(task: FireTask) -> np.ndarray:
    """(n_agents, 9) bool safety-shield masks; see :meth:`FireTask.safe_moves`."""
    return np.stack([task.safe_moves(i) for i in range(task.config.n_agents)])


def _masked(logits: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
    return logits if mask is None else logits.masked_fill(~mask, -1e9)


# ---- network -------------------------------------------------------------------------


@dataclass
class NetConfig:
    arch: str = "resnet"  # or "cnn": the original three-layer network
    zooms: tuple[int, ...] = (1, 4)  # cells per pixel of each egocentric view
    widths: tuple[int, ...] = (16, 32, 32)  # channels per residual stage
    blocks: int = 1  # residual blocks per stage
    hidden: int = 256

    @property
    def channels(self) -> int:
        return len(self.zooms) * (FireTask.N_CHANNELS + 1)

    @classmethod
    def from_dict(cls, d: dict | None) -> NetConfig:
        if d is None:  # checkpoints from before NetConfig
            return cls(arch="cnn", zooms=(1,))
        return cls(**{k: tuple(v) if isinstance(v, list) else v for k, v in d.items()})


def _norm(c: int) -> nn.GroupNorm:
    return nn.GroupNorm(min(8, c), c)


class ResBlock(nn.Module):
    """Pre-activation residual block (He et al. 2016) with GroupNorm and SiLU."""

    def __init__(self, c: int):
        super().__init__()
        self.body = nn.Sequential(
            _norm(c), nn.SiLU(), nn.Conv2d(c, c, 3, padding=1),
            _norm(c), nn.SiLU(), nn.Conv2d(c, c, 3, padding=1),
        )  # fmt: skip

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.body(x)


class ActorCritic(nn.Module):
    def __init__(self, config: NetConfig | None = None, window: int = WINDOW):
        super().__init__()
        cfg = config or NetConfig()
        self.config = cfg
        if cfg.arch == "cnn":
            self.n_scalars = 3
            self.encoder = nn.Sequential(
                nn.Conv2d(cfg.channels, 32, 3, padding=1), nn.ReLU(),
                nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.ReLU(),
                nn.Conv2d(64, 64, 3, stride=2, padding=1), nn.ReLU(),
                nn.Flatten(),
            )  # fmt: skip
            act: type[nn.Module] = nn.ReLU
        elif cfg.arch == "resnet":
            self.n_scalars = N_SCALARS
            lin = torch.linspace(-1, 1, window)
            gy, gx = torch.meshgrid(lin, lin, indexing="ij")
            self.register_buffer("coords", torch.stack([gx, gy])[None], persistent=False)
            layers: list[nn.Module] = []
            c_in = cfg.channels + 2
            for c in cfg.widths:
                layers += [nn.Conv2d(c_in, c, 3, padding=1), nn.MaxPool2d(3, 2, padding=1)]
                layers += [ResBlock(c) for _ in range(cfg.blocks)]
                c_in = c
            layers += [_norm(c_in), nn.SiLU(), nn.Flatten()]
            self.encoder = nn.Sequential(*layers)
            act = nn.SiLU
        else:
            raise ValueError(f"unknown arch {cfg.arch!r}")
        with torch.no_grad():
            flat = self._encode(torch.zeros(1, cfg.channels, window, window)).shape[1]
        self.trunk = nn.Sequential(nn.Linear(flat + self.n_scalars, cfg.hidden), act())
        self.move = nn.Linear(cfg.hidden, N_MOVES)
        self.dig = nn.Linear(cfg.hidden, 2)
        self.value = nn.Linear(cfg.hidden, 1)
        if cfg.arch == "resnet":
            for head, gain in ((self.move, 0.01), (self.dig, 0.01), (self.value, 1.0)):
                nn.init.orthogonal_(head.weight, gain)
                nn.init.zeros_(head.bias)

    def _encode(self, views: torch.Tensor) -> torch.Tensor:
        if self.config.arch == "resnet":
            views = torch.cat([views, self.coords.expand(len(views), -1, -1, -1)], 1)
        return self.encoder(views)

    def forward(self, views: torch.Tensor, scalars: torch.Tensor):
        h = self.trunk(torch.cat([self._encode(views), scalars[:, : self.n_scalars]], 1))
        return self.move(h), self.dig(h), self.value(h).squeeze(-1)

    def dist(self, views, scalars, mask=None):
        move, dig, value = self(views, scalars)
        return (
            torch.distributions.Categorical(logits=_masked(move, mask)),
            torch.distributions.Categorical(logits=dig),
            value,
        )


def pick_device(name: str = "auto") -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


# ---- imitation -----------------------------------------------------------------------


@dataclass
class Demos:
    """Expert samples: views stored as uint8 (all channels lie in [0, 1]) to save memory."""

    views: np.ndarray  # (N, C, W, W) uint8
    scalars: np.ndarray  # (N, N_SCALARS) float32
    move: np.ndarray  # (N,) int64
    dig: np.ndarray  # (N,) int64
    ret: np.ndarray  # (N,) float32, discounted scaled reward-to-go (value targets)

    def __len__(self) -> int:
        return len(self.move)


def collect_demos(
    policy,
    task_config: TaskConfig,
    episodes: int,
    *,
    zooms: tuple[int, ...] = NetConfig.zooms,
    seed: int = 0,
    gamma: float = 0.99,
    reward_scale: float = 0.1,
    actor=None,
) -> Demos:
    """Record expert ``policy`` labels (e.g. :class:`~simfire.rl.policies.PerimeterPolicy`)
    with discounted returns for the value head.

    With ``actor`` (e.g. a :class:`PPOPolicy`), the actor drives and the expert only labels
    the states the actor visits: a DAgger round. The returns are then the actor's.
    """
    rng = np.random.default_rng(seed)
    task = FireTask(task_config)
    views, scal, moves, digs, rets = [], [], [], [], []
    for _ in range(episodes):
        task.reset(seed=int(rng.integers(2**31)))
        policy.reset(task)
        if actor is not None:
            actor.reset(task)
        rewards = []
        for _ in range(task.config.max_steps):
            v, s = features(task, zooms)
            a = policy.act(task)
            views.append(np.round(np.clip(v, 0, 1) * 255).astype(np.uint8))
            scal.append(s)
            moves.append(a[:, 0])
            digs.append(a[:, 1])
            r, term, trunc, _ = task.step(a if actor is None else actor.act(task))
            rewards.append(np.full(len(a), r * reward_scale, np.float32))
            if term or trunc:
                break
        episode = []
        g = np.zeros_like(rewards[-1])
        for r in reversed(rewards):
            g = r + gamma * g
            episode.append(g)
        rets.extend(reversed(episode))
    return Demos(
        np.concatenate(views),
        np.concatenate(scal).astype(np.float32),
        np.concatenate(moves).astype(np.int64),
        np.concatenate(digs).astype(np.int64),
        np.concatenate(rets).astype(np.float32),
    )


def behavior_clone(
    demos: Demos,
    *,
    epochs: int = 4,
    batch: int = 512,
    lr: float = 1e-3,
    device: str = "auto",
    seed: int = 0,
    net: ActorCritic | None = None,
    net_config: NetConfig | None = None,
    log=print,
) -> ActorCritic:
    """Fit a network to expert actions (cross-entropy) and returns (value regression), with
    AdamW and a cosine learning-rate schedule."""
    dev = pick_device(device)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = (net or ActorCritic(net_config)).to(dev).train()
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    n = len(demos)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs * -(-n // batch))
    for epoch in range(epochs):
        perm = rng.permutation(n)
        losses, correct = [], 0
        for k in range(0, n, batch):
            idx = perm[k : k + batch]
            v = torch.from_numpy(demos.views[idx]).to(dev).float() / 255.0
            s = torch.from_numpy(demos.scalars[idx]).to(dev)
            move, dig, value = net(v, s)
            tm = torch.from_numpy(demos.move[idx]).to(dev)
            td = torch.from_numpy(demos.dig[idx]).to(dev)
            tr = torch.from_numpy(demos.ret[idx]).to(dev)
            loss = (
                nn.functional.cross_entropy(move, tm)
                + nn.functional.cross_entropy(dig, td)
                + 0.5 * (value - tr).pow(2).mean()
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            losses.append(loss.item())
            correct += int(((move.argmax(1) == tm) & (dig.argmax(1) == td)).sum())
        if log:
            log(f"bc epoch {epoch}: loss {np.mean(losses):.3f}, action accuracy {correct / n:.3f}")
    return net


def merge(a: Demos, b: Demos) -> Demos:
    return Demos(
        *(np.concatenate([x, y]) for x, y in zip(vars(a).values(), vars(b).values(), strict=True))
    )


def dagger(
    expert,
    task_config: TaskConfig,
    *,
    net_config: NetConfig | None = None,
    demo_episodes: int = 250,
    rounds: int = 4,
    episodes_per_round: int = 60,
    epochs: int = 25,
    seed: int = 0,
    device: str = "auto",
    log=print,
) -> ActorCritic:
    """Behavior cloning of ``expert`` followed by DAgger rounds (Ross et al. 2011): the
    learner drives, the expert labels, and the learner retrains on everything so far."""
    cfg = net_config or NetConfig()
    demos = collect_demos(expert, task_config, demo_episodes, zooms=cfg.zooms, seed=seed)
    bc = dict(epochs=epochs, device=device, seed=seed, net_config=cfg, log=None)
    net = behavior_clone(demos, **bc)
    if log:
        log(f"behavior cloning: {len(demos)} samples")
    for k in range(rounds):
        learner = PPOPolicy(net.cpu())
        more = collect_demos(
            expert,
            task_config,
            episodes_per_round,
            zooms=cfg.zooms,
            seed=seed + 1 + k,
            actor=learner,
        )
        demos = merge(demos, more)
        net = behavior_clone(demos, **bc)
        if log:
            log(f"dagger round {k + 1}: {len(demos)} samples")
    return net


# ---- PPO -----------------------------------------------------------------------------


@dataclass
class PPOConfig:
    total_steps: int = 500_000
    n_envs: int = 16
    rollout: int = 128
    epochs: int = 4
    minibatch: int = 1024
    lr: float = 3e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip: float = 0.2
    entropy: float = 0.01
    value_coef: float = 0.5
    reward_scale: float = 0.1
    # Stop an update's epochs early once the approximate KL to the rollout policy exceeds
    # 1.5x this (None disables).
    target_kl: float | None = 0.03
    seed: int = 0
    device: str = "auto"
    # Mask moves into flames while sampling and in the update (a safety shield).
    shield: bool = True
    # Linearly anneal the learning rate to zero.
    anneal: bool = True
    # Score the greedy policy on this many validation seeds every ``eval_every`` iterations
    # (0 disables) and keep the best checkpoint.
    eval_every: int = 25
    eval_episodes: int = 16
    net: NetConfig = field(default_factory=NetConfig)


def validate(net: ActorCritic, task_config: TaskConfig, episodes: int, device) -> dict:
    """Greedy, shielded policy on the first ``episodes`` validation seeds."""
    from simfire.rl.bench import VALIDATION_SEEDS, iqm
    from simfire.rl.policies import evaluate

    seeds = VALIDATION_SEEDS[:episodes]
    results = evaluate(PPOPolicy(net, device=str(device)), task_config, seeds)
    net.train()
    saved = np.array([r["saved_ha"] for r in results])
    return {
        "val_iqm": iqm(saved),
        "val_mean": float(saved.mean()),
        "val_burnover": float(np.mean([r["burned_over"] > 0 for r in results])),
    }


def train(
    task_config: TaskConfig | None = None,
    config: PPOConfig | None = None,
    *,
    net: ActorCritic | None = None,
    out: str | Path | None = None,
    logdir: str | Path | None = None,
    log=print,
) -> tuple[ActorCritic, list[dict]]:
    """Train a policy with PPO, from scratch or from ``net`` (e.g. from :func:`dagger`).

    Returns the final network and per-iteration statistics. With ``out``, the final
    checkpoint is saved there and the best one by validation IQM next to it as
    ``<stem>.best.pt``. With ``logdir``, statistics also go to TensorBoard.
    """
    tc = task_config or TaskConfig()
    pc = config or PPOConfig()
    device = pick_device(pc.device)
    torch.manual_seed(pc.seed)
    rng = np.random.default_rng(pc.seed)
    net = (net or ActorCritic(pc.net)).to(device).train()
    pc.net = net.config
    zooms = net.config.zooms
    opt = torch.optim.Adam(net.parameters(), lr=pc.lr, eps=1e-5)
    writer = None
    if logdir is not None:
        from torch.utils.tensorboard import SummaryWriter

        writer = SummaryWriter(str(logdir))
        writer.add_text("config", f"task: {asdict(tc)}\n\nppo: {asdict(pc)}")
    out = Path(out) if out is not None else None
    best = -np.inf

    tasks = [FireTask(tc) for _ in range(pc.n_envs)]
    for t in tasks:
        t.reset(seed=int(rng.integers(2**31)))
    a = tc.n_agents
    n = pc.n_envs * a  # samples per step (resources share the policy and the reward)
    shape = (pc.rollout, n)
    views_buf = np.zeros((*shape, net.config.channels, WINDOW, WINDOW), np.float32)
    scalar_buf = np.zeros((*shape, N_SCALARS), np.float32)
    move_buf = np.zeros(shape, np.int64)
    dig_buf = np.zeros(shape, np.int64)
    logp_buf = np.zeros(shape, np.float32)
    value_buf = np.zeros(shape, np.float32)
    reward_buf = np.zeros(shape, np.float32)
    mask_buf = np.ones((*shape, N_MOVES), bool)
    done_buf = np.zeros(shape, np.float32)

    def observe() -> tuple[np.ndarray, np.ndarray]:
        obs = [features(t, zooms) for t in tasks]
        return np.concatenate([o[0] for o in obs]), np.concatenate([o[1] for o in obs])

    history: list[dict] = []
    episode_returns: list[float] = []
    episode_saved: list[float] = []
    running = np.zeros(pc.n_envs)
    steps, start = 0, time.perf_counter()
    iterations = max(1, pc.total_steps // (pc.rollout * pc.n_envs))
    for it in range(iterations):
        if pc.anneal:
            for g in opt.param_groups:
                g["lr"] = pc.lr * (1 - it / iterations)
        t_roll = time.perf_counter()
        for s in range(pc.rollout):
            views, scal = observe()
            if pc.shield:
                mask_buf[s] = np.concatenate([move_masks(t) for t in tasks])
            with torch.no_grad():
                dm, dd, v = net.dist(
                    torch.from_numpy(views).to(device),
                    torch.from_numpy(scal).to(device),
                    torch.from_numpy(mask_buf[s]).to(device),
                )
                move, dig = dm.sample(), dd.sample()
                logp = dm.log_prob(move) + dd.log_prob(dig)
            views_buf[s], scalar_buf[s] = views, scal
            move_buf[s], dig_buf[s] = move.cpu().numpy(), dig.cpu().numpy()
            logp_buf[s], value_buf[s] = logp.cpu().numpy(), v.cpu().numpy()
            actions = np.stack([move_buf[s], dig_buf[s]], 1).reshape(pc.n_envs, a, 2)
            for e, t in enumerate(tasks):
                r, term, trunc, info = t.step(actions[e])
                running[e] += r
                reward_buf[s, e * a : (e + 1) * a] = r * pc.reward_scale
                if term or trunc:
                    # The horizon is terminal (the task sets ``terminated`` there): the
                    # reward is defined against a fixed-length baseline, so no bootstrap.
                    done_buf[s, e * a : (e + 1) * a] = 1.0
                    episode_returns.append(running[e])
                    episode_saved.append(info["saved_ha"])
                    running[e] = 0.0
                    t.reset(seed=int(rng.integers(2**31)))
                else:
                    done_buf[s, e * a : (e + 1) * a] = 0.0
            steps += pc.n_envs
        t_update = time.perf_counter()

        # Bootstrap and GAE.
        views, scal = observe()
        with torch.no_grad():
            _, _, last = net(torch.from_numpy(views).to(device), torch.from_numpy(scal).to(device))
        last = last.cpu().numpy()
        adv = np.zeros(shape, np.float32)
        gae = np.zeros(n, np.float32)
        for s in reversed(range(pc.rollout)):
            nxt = last if s == pc.rollout - 1 else value_buf[s + 1]
            live = 1.0 - done_buf[s]
            delta = reward_buf[s] + pc.gamma * nxt * live - value_buf[s]
            gae = delta + pc.gamma * pc.gae_lambda * live * gae
            adv[s] = gae
        ret = adv + value_buf

        flat = pc.rollout * n
        b_views = torch.from_numpy(views_buf.reshape(flat, *views_buf.shape[2:])).to(device)
        b_scal = torch.from_numpy(scalar_buf.reshape(flat, N_SCALARS)).to(device)
        b_move = torch.from_numpy(move_buf.reshape(flat)).to(device)
        b_dig = torch.from_numpy(dig_buf.reshape(flat)).to(device)
        b_logp = torch.from_numpy(logp_buf.reshape(flat)).to(device)
        b_adv = torch.from_numpy(adv.reshape(flat)).to(device)
        b_ret = torch.from_numpy(ret.reshape(flat)).to(device)
        b_mask = torch.from_numpy(mask_buf.reshape(flat, N_MOVES)).to(device)
        stats, epochs_run, stop = [], 0, False
        for _ in range(pc.epochs):
            perm = torch.from_numpy(rng.permutation(flat)).to(device)
            for k in range(0, flat, pc.minibatch):
                idx = perm[k : k + pc.minibatch]
                dm, dd, v = net.dist(b_views[idx], b_scal[idx], b_mask[idx])
                logp = dm.log_prob(b_move[idx]) + dd.log_prob(b_dig[idx])
                log_ratio = logp - b_logp[idx]
                ratio = log_ratio.exp()
                with torch.no_grad():
                    # Schulman's low-variance estimator of KL(old || new).
                    kl = ((ratio - 1) - log_ratio).mean().item()
                    clipped = ((ratio - 1).abs() > pc.clip).float().mean().item()
                if pc.target_kl is not None and kl > 1.5 * pc.target_kl:
                    stop = True
                    break
                a_ = b_adv[idx]
                a_ = (a_ - a_.mean()) / (a_.std() + 1e-8)
                pg = -torch.min(ratio * a_, ratio.clamp(1 - pc.clip, 1 + pc.clip) * a_).mean()
                vf = (v - b_ret[idx]).pow(2).mean()
                ent = (dm.entropy() + dd.entropy()).mean()
                loss = pg + pc.value_coef * vf - pc.entropy * ent
                opt.zero_grad()
                loss.backward()
                grad_norm = nn.utils.clip_grad_norm_(net.parameters(), 0.5)
                opt.step()
                stats.append((pg.item(), vf.item(), ent.item(), kl, clipped, grad_norm.item()))
            epochs_run += 1
            if stop:
                break
        t_end = time.perf_counter()
        st = np.array(stats) if stats else np.full((1, 6), np.nan)
        recent = episode_returns[-100:]
        row = {
            "iteration": it,
            "steps": steps,
            "episodes": len(episode_returns),
            "return": float(np.mean(recent)) if recent else float("nan"),
            "saved_ha": float(np.mean(episode_saved[-100:])) if recent else float("nan"),
            "policy_loss": float(st[:, 0].mean()),
            "value_loss": float(st[:, 1].mean()),
            "entropy": float(st[:, 2].mean()),
            "approx_kl": float(st[:, 3].mean()),
            "clip_fraction": float(st[:, 4].mean()),
            "grad_norm": float(st[:, 5].mean()),
            "epochs": epochs_run,
            "explained_variance": float(1 - np.var(ret - value_buf) / (np.var(ret) + 1e-8)),
            "lr": opt.param_groups[0]["lr"],
            "rollout_s": t_update - t_roll,
            "update_s": t_end - t_update,
            "steps_per_s": steps / (t_end - start),
        }
        last_it = it == iterations - 1
        if pc.eval_every and ((it + 1) % pc.eval_every == 0 or last_it):
            row.update(validate(net, tc, pc.eval_episodes, device))
            if out is not None and row["val_iqm"] > best:
                best = row["val_iqm"]
                save(net, out.with_suffix(".best.pt"), tc, history + [row], pc, device)
        history.append(row)
        if writer is not None:
            for k, v in row.items():
                if k != "iteration":
                    writer.add_scalar(f"ppo/{k}", v, steps)
        if log and (it % 10 == 0 or last_it or "val_iqm" in row):
            val = f"  val IQM {row['val_iqm']:6.1f} ha" if "val_iqm" in row else ""
            log(
                f"it {it:4d}  steps {steps:8d}  return {row['return']:7.1f}  "
                f"saved {row['saved_ha']:6.1f} ha  entropy {row['entropy']:.2f}  "
                f"kl {row['approx_kl']:.3f}  ev {row['explained_variance']:.2f}  "
                f"{row['steps_per_s']:.0f} steps/s{val}"
            )
    if writer is not None:
        writer.close()
    if out is not None:
        save(net, out, tc, history, pc, device)
    return net, history


def save(
    net: ActorCritic,
    path,
    task_config: TaskConfig,
    history: list[dict],
    ppo_config: PPOConfig | None = None,
    device: torch.device | str | None = None,
) -> None:
    """A self-describing checkpoint: weights, network, task and training configs, history,
    and the resolved device it was trained on (by default, where the weights are now)."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    if device is None:
        device = next(net.parameters()).device
    torch.save(
        {
            "state_dict": net.state_dict(),
            "net": asdict(net.config),
            "task": asdict(task_config),
            "ppo": asdict(ppo_config) if ppo_config else None,
            "history": history,
            "device": str(torch.device(device)),
            "torch": str(torch.__version__),
        },
        path,
    )


class PPOPolicy:
    """A trained network as a policy for :func:`simfire.rl.evaluate` (greedy by default)."""

    def __init__(
        self, net: ActorCritic, *, greedy: bool = True, shield: bool = True, device: str = "cpu"
    ):
        self.net = net.to(device).eval()
        self.greedy = greedy
        self.shield = shield
        self.device = torch.device(device)

    @classmethod
    def load(cls, path, **kw) -> PPOPolicy:
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        net = ActorCritic(NetConfig.from_dict(ckpt.get("net")))
        net.load_state_dict(ckpt["state_dict"])
        return cls(net, **kw)

    def reset(self, task: FireTask) -> None:
        pass

    def act(self, task: FireTask) -> np.ndarray:
        views, scal = features(task, self.net.config.zooms)
        with torch.no_grad():
            move, dig, _ = self.net(
                torch.from_numpy(views).to(self.device), torch.from_numpy(scal).to(self.device)
            )
        if self.shield:
            move = _masked(move, torch.from_numpy(move_masks(task)).to(self.device))
        if self.greedy:
            return np.stack([move.argmax(1).cpu().numpy(), dig.argmax(1).cpu().numpy()], 1)
        m = torch.distributions.Categorical(logits=move).sample()
        d = torch.distributions.Categorical(logits=dig).sample()
        return np.stack([m.cpu().numpy(), d.cpu().numpy()], 1)
