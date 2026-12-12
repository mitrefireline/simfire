"""Probabilistic scores (N25) on tiny hand-computed cases."""

import numpy as np
import pytest
from simfire import ensemble, probscore


def test_brier_and_skill_by_hand():
    p = [0.0, 0.5, 1.0, 0.25]
    o = [0, 1, 1, 0]
    # (0 + 0.25 + 0 + 0.0625) / 4
    assert probscore.brier(p, o) == pytest.approx(0.078125)
    det = [0, 0, 1, 1]  # a 0/1 forecast: its Brier score is the share of cells it gets wrong
    assert probscore.brier(det, o) == pytest.approx(0.5)
    assert probscore.brier_skill(0.078125, 0.5) == pytest.approx(0.84375)
    assert probscore.brier_skill(0.5, 0.5) == 0.0
    assert probscore.brier_skill(0.75, 0.5) == pytest.approx(-0.5)
    assert probscore.brier_skill(0.1, 0.0) is None  # perfect reference
    with pytest.raises(ValueError):
        probscore.brier([0.5, 1.2], [0, 1])
    with pytest.raises(ValueError):
        probscore.brier([0.5], [0, 1])
    with pytest.raises(ValueError):
        probscore.brier([], [])


def test_auc_by_hand_with_ties():
    # Every burned cell above every unburned one.
    assert probscore.roc_auc([0.0, 0.5, 1.0, 0.25], [0, 1, 1, 0]) == 1.0
    # Burned {0.5, 1}, unburned {0.5, 0}: pairs 0.5 (tie) + 1 + 1 + 1 = 3.5 of 4.
    assert probscore.roc_auc([0.5, 0.5, 0.0, 1.0], [1, 0, 0, 1]) == pytest.approx(0.875)
    # A 0/1 forecast: burned {0, 1}, unburned {0, 1}: 0.5 + 0 + 1 + 0.5 = 2 of 4.
    assert probscore.roc_auc([0, 0, 1, 1], [0, 1, 1, 0]) == pytest.approx(0.5)
    # Reversed ranking.
    assert probscore.roc_auc([1.0, 0.0], [0, 1]) == 0.0
    # One class only: undefined.
    assert probscore.roc_auc([0.2, 0.4], [1, 1]) is None
    # Matches the pairwise definition on random data with many ties.
    rng = np.random.default_rng(1)
    p = rng.integers(0, 5, 300) / 4
    o = rng.random(300) < p * 0.8
    pos, neg = p[o], p[~o]
    pairs = (pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()
    assert probscore.roc_auc(p, o) == pytest.approx(pairs / (len(pos) * len(neg)))


def test_reliability_table_by_hand():
    p = [0.0, 0.0, 0.05, 0.1, 0.15, 1.0]
    o = [0, 1, 1, 0, 1, 1]
    rows = probscore.reliability(p, o)
    assert [r["bin"] for r in rows][:3] == ["0", "(0, 0.1]", "(0.1, 0.2]"]
    assert rows[-1]["bin"] == "(0.9, 1]"
    assert len(rows) == 11
    by = {r["bin"]: r for r in rows}
    assert by["0"]["cells"] == 2 and by["0"]["observed_frequency"] == 0.5
    assert by["0"]["forecast_mean"] == 0.0
    assert by["(0, 0.1]"]["cells"] == 2  # 0.05 and 0.1 (upper edge included)
    assert by["(0, 0.1]"]["forecast_mean"] == pytest.approx(0.075)
    assert by["(0, 0.1]"]["observed_frequency"] == 0.5
    assert by["(0.1, 0.2]"]["cells"] == 1 and by["(0.1, 0.2]"]["observed_frequency"] == 1.0
    assert by["(0.9, 1]"]["cells"] == 1 and by["(0.9, 1]"]["forecast_mean"] == 1.0
    assert by["(0.5, 0.6]"]["cells"] == 0 and by["(0.5, 0.6]"]["observed_frequency"] is None
    assert sum(r["cells"] for r in rows) == len(p)
    # Pooling two tables weights by cells.
    other = probscore.reliability([0.0, 0.1], [0, 0])
    pooled = {r["bin"]: r for r in probscore.merge_reliability([rows, other])}
    assert pooled["0"]["cells"] == 3 and pooled["0"]["observed_frequency"] == pytest.approx(1 / 3)
    assert pooled["(0, 0.1]"]["forecast_mean"] == pytest.approx((0.05 + 0.1 + 0.1) / 3)
    assert "| 0 | 3 |" in probscore.reliability_markdown(list(pooled.values()))


def test_replay_domain_drops_unburnable_and_start_cells():
    fuel = np.array([[102, 91, 98], [0, 165, 102]], np.uint8)  # GR2, urban, water, none, TU5
    start = np.zeros(fuel.shape, bool)
    start[1, 2] = True
    dom = probscore.replay_domain(fuel, start)
    assert dom.tolist() == [[True, False, False], [False, True, False]]


def test_scores_pool_the_free_phase_on_the_domain_only():
    domain = np.array([[True, True, False]])
    observed = [np.array([[True, False, True]]), np.array([[True, True, True]])]
    det = [np.array([[False, False, True]]), np.array([[True, False, False]])]
    prob = [np.array([[0.5, 0.0, 0.0]]), np.array([[1.0, 0.5, 0.0]])]
    # Unburnable third cell: observed burned, forecast 0 by both; it must not count.
    s = ensemble.score_replay_ensemble(prob, det, observed, [False, True], domain, phase="free")
    assert s["perimeters"] == 1 and s["domain_cells"] == 2
    # Free phase = the first perimeter: cells (0.5 vs 1) and (0 vs 0); det (0 vs 1), (0 vs 0).
    assert s["brier"] == pytest.approx(0.125) and s["brier_det"] == pytest.approx(0.5)
    assert s["brier_skill"] == pytest.approx(0.75)
    assert s["auc"] == 1.0 and s["auc_det"] == 0.5
    assert s["observed_share"] == 0.5
    # Dice is over the whole grid, as replay Dice: p >= 0.5 burns cell 0 only.
    assert s["dice_p50"] == [pytest.approx(2 * 1 / (1 + 2))]
    assert s["dice_det"] == [pytest.approx(2 * 1 / (1 + 2))]
    a = ensemble.score_replay_ensemble(prob, det, observed, [False, True], domain, phase="all")
    # Both perimeters pooled: errors 0.25, 0, 0, 0.25 vs det 1, 0, 0, 1.
    assert a["perimeters"] == 2
    assert a["brier"] == pytest.approx(0.125) and a["brier_det"] == pytest.approx(0.5)
    with pytest.raises(ValueError, match="phase"):
        ensemble.score_replay_ensemble(prob, det, observed, [False, True], domain, phase="held")
