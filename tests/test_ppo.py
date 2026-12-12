"""PPO trainer smoke test: a few updates on CPU, a checkpoint round trip, valid actions."""

import numpy as np
from simfire.rl import FireTask, TaskConfig, evaluate
from simfire.rl.ppo import (
    WINDOW,
    ActorCritic,
    NetConfig,
    PPOConfig,
    PPOPolicy,
    egocentric,
    train,
)


def test_egocentric_view_is_centered_and_marks_the_outside():
    task = FireTask(TaskConfig(size=32))
    task.reset(seed=0)
    task.positions[0] = (0, 0)
    view = egocentric(task, 0)
    r = WINDOW // 2
    assert view.shape == (FireTask.N_CHANNELS + 1, WINDOW, WINDOW)
    assert view[5, r, r] == 1.0  # the resource is at the center
    assert view[-1, r - 1, r] == 1.0 and view[-1, r, r] == 0.0  # north of row 0 is outside


def test_coarse_view_is_centered_and_averages_cells():
    task = FireTask(TaskConfig(size=32))
    task.reset(seed=0)
    task.positions[0] = (10, 20)
    c = FireTask.N_CHANNELS + 1
    view = egocentric(task, 0, zooms=(1, 4))
    r = WINDOW // 2
    assert view.shape == (2 * c, WINDOW, WINDOW)
    np.testing.assert_allclose(view[c + 5, r, r], 1 / 16)  # one of the 4 x 4 cells
    assert view[c + 5].sum() == np.float32(1 / 16)
    # The coarse view covers 132 cells: the whole 32-cell map plus outside.
    outside = view[2 * c - 1]
    assert outside[r, r] == 0.0 and outside[0, 0] == 1.0
    np.testing.assert_allclose(view[c + 1].sum() * 16, task.observation(0)[1].sum(), rtol=1e-5)


def test_train_validates_keeps_the_best_and_loads(tmp_path):
    cfg = TaskConfig(size=32, horizon_minutes=120)
    pc = PPOConfig(
        total_steps=512, n_envs=4, rollout=64, device="cpu", eval_every=1, eval_episodes=2
    )
    out = tmp_path / "p.pt"
    net, history = train(cfg, pc, out=out, logdir=tmp_path / "tb", log=None)
    assert len(history) == 2 and np.isfinite(history[-1]["value_loss"])
    for key in ("approx_kl", "clip_fraction", "explained_variance", "val_iqm"):
        assert key in history[-1], key
    assert out.exists() and out.with_suffix(".best.pt").exists()
    import torch

    for path in (out, out.with_suffix(".best.pt")):
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        assert ckpt["device"] == "cpu" and ckpt["torch"] == torch.__version__
    assert any((tmp_path / "tb").iterdir())
    policy = PPOPolicy.load(out)
    assert policy.net.config == NetConfig()
    results = evaluate(policy, cfg, seeds=range(2), max_steps=20)
    assert len(results) == 2
    task = FireTask(cfg)
    task.reset(seed=3)
    a = policy.act(task)
    assert a.shape == (1, 2) and 0 <= a[0, 0] < 9 and a[0, 1] in (0, 1)


def test_legacy_checkpoints_load(tmp_path):
    import torch

    legacy = ActorCritic(NetConfig(arch="cnn", zooms=(1,)))
    path = tmp_path / "old.pt"
    torch.save({"state_dict": legacy.state_dict(), "task": {}, "history": []}, path)
    policy = PPOPolicy.load(path)
    assert policy.net.config.arch == "cnn"
    task = FireTask(TaskConfig(size=32))
    task.reset(seed=0)
    assert policy.act(task).shape == (1, 2)


def test_behavior_cloning_and_dagger_learn_the_expert():
    from simfire.rl import PerimeterPolicy
    from simfire.rl.ppo import behavior_clone, collect_demos, dagger

    cfg = TaskConfig(size=32, horizon_minutes=120)
    demos = collect_demos(PerimeterPolicy(), cfg, 3, seed=1)
    assert demos.views.dtype == np.uint8 and len(demos) > 20
    assert demos.ret.shape == demos.move.shape
    net = behavior_clone(demos, epochs=100, batch=32, device="cpu", log=None)
    policy = PPOPolicy(net)
    # It reproduces most of the expert's own actions on the training states.
    task = FireTask(cfg)
    task.reset(seed=1)
    import torch

    with torch.no_grad():
        move, dig, _ = net(
            torch.from_numpy(demos.views).float() / 255, torch.from_numpy(demos.scalars)
        )
    agree = ((move.argmax(1).numpy() == demos.move) & (dig.argmax(1).numpy() == demos.dig)).mean()
    assert agree > 0.8, agree
    assert policy.act(task).shape == (1, 2)
    # One DAgger round runs end to end and grows the dataset.
    net = dagger(
        PerimeterPolicy(),
        cfg,
        demo_episodes=2,
        rounds=1,
        episodes_per_round=1,
        epochs=2,
        device="cpu",
        log=None,
    )
    assert isinstance(net, torch.nn.Module)


def test_cpu_training_is_reproducible_from_a_seed():
    # GPU/MPS runs are not bitwise reproducible (see the ppo module docstring); CPU runs are.
    import torch

    cfg = TaskConfig(size=32, horizon_minutes=60)
    pc = PPOConfig(total_steps=256, n_envs=2, rollout=64, device="cpu", eval_every=0, seed=7)
    a, _ = train(cfg, pc, log=None)
    b, _ = train(cfg, pc, log=None)
    for (k, x), y in zip(a.state_dict().items(), b.state_dict().values(), strict=True):
        assert torch.equal(x, y), k
