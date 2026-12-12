"""Scores for a burn-probability forecast against an observed burned mask (N25).

Every scorer takes a forecast probability per cell ``p`` (in [0, 1]) and the observed
outcome ``o`` (burned or not), both already restricted to the scoring domain: flatten and
mask them first (:func:`domain_values`). A deterministic run is a forecast too, with ``p``
0 or 1, so the same scorers compare an ensemble with a single run.

- **Brier score** (:func:`brier`): the mean of ``(p - o)²`` over the domain's cells. 0 is
  perfect. For a 0/1 forecast it is the share of cells it gets wrong.
- **Brier skill score** (:func:`brier_skill`): ``1 - BS / BS_ref`` against a reference
  forecast (here the deterministic run). Above 0 the forecast beats the reference; 1 is
  perfect; below 0 it is worse.
- **Reliability table** (:func:`reliability`): cells binned by forecast probability, with
  each bin's mean forecast and the share of its cells that burned. A reliable forecast has
  the two equal in every bin: of the cells given 30%, 30% burned.
- **Area under the ROC curve** (:func:`roc_auc`): the chance that a randomly chosen burned
  cell got a higher probability than a randomly chosen unburned one (ties count half). 0.5
  is no skill, 1 a perfect ranking. It ignores calibration: any increasing transform of
  ``p`` scores the same.

The domain decides what these numbers mean. Cells that can't burn, or that nobody would
forecast (far outside the fire), are easy negatives: they lower every Brier score and
raise every AUC without saying anything about the forecast. :mod:`simfire.ensemble` scores
replays on the burnable cells of the simulation grid, leaving out the cells already
burning at ignition (:func:`replay_domain`).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

#: Upper edges of the reliability bins above 0. Probability 0 exactly is its own bin (most
#: cells, and the one a member count can't put anywhere else), then (0, 0.1], (0.1, 0.2],
#: ... (0.9, 1].
RELIABILITY_EDGES = tuple(round(0.1 * k, 1) for k in range(1, 11))


def _check(p: np.ndarray, o: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    p = np.asarray(p, dtype=np.float64).ravel()
    o = np.asarray(o).ravel()
    if p.shape != o.shape:
        raise ValueError(f"forecast and outcome differ in size: {p.size} vs {o.size}")
    if p.size and (np.isnan(p).any() or p.min() < 0 or p.max() > 1):
        raise ValueError("probabilities must be in [0, 1]")
    return p, o.astype(bool)


def brier(p, o) -> float:
    """Mean squared difference between forecast probability and outcome (0 = perfect)."""
    p, o = _check(p, o)
    if not p.size:
        raise ValueError("no cells to score")
    return float(np.mean((p - o) ** 2))


def brier_skill(bs: float, bs_ref: float) -> float | None:
    """``1 - bs / bs_ref``; None when the reference is perfect (``bs_ref`` 0)."""
    return None if bs_ref == 0 else 1.0 - bs / bs_ref


def roc_auc(p, o) -> float | None:
    """Area under the ROC curve: P(p of a burned cell > p of an unburned one), ties counted
    half (the Mann-Whitney U statistic over cells). None when either class is empty."""
    p, o = _check(p, o)
    n_pos = int(o.sum())
    n_neg = o.size - n_pos
    if not n_pos or not n_neg:
        return None
    # Average ranks over ties: few distinct probabilities (k / members), so rank by value.
    values, inverse, counts = np.unique(p, return_inverse=True, return_counts=True)
    upper = np.cumsum(counts)
    mid_rank = upper - (counts - 1) / 2.0  # 1-based average rank of each distinct value
    pos_rank_sum = float(np.sum(mid_rank[inverse[o]]))
    u = pos_rank_sum - n_pos * (n_pos + 1) / 2.0
    return u / (n_pos * n_neg)


def reliability(p, o, edges: Sequence[float] = RELIABILITY_EDGES) -> list[dict[str, Any]]:
    """Rows of a reliability table: the bin ``p == 0``, then ``(lo, hi]`` for each upper edge
    in ``edges``. Each row has the bin, its cell count, the mean forecast probability and
    the observed burned frequency (None for an empty bin)."""
    p, o = _check(p, o)
    bins = [("0", 0.0, 0.0, p == 0)]
    lo = 0.0
    for hi in edges:
        bins.append((f"({lo:g}, {hi:g}]", lo, float(hi), (p > lo) & (p <= hi)))
        lo = float(hi)
    rows = []
    for name, lo, hi, sel in bins:
        n = int(sel.sum())
        rows.append(
            {
                "bin": name,
                "lo": lo,
                "hi": hi,
                "cells": n,
                "burned": int(o[sel].sum()),
                "forecast_mean": float(p[sel].mean()) if n else None,
                "observed_frequency": float(o[sel].mean()) if n else None,
            }
        )
    return rows


def merge_reliability(tables: Sequence[list[dict[str, Any]]]) -> list[dict[str, Any]]:
    """Pool reliability tables with the same bins (cells summed, means cell-weighted)."""
    out = []
    for rows in zip(*tables, strict=True):
        n = sum(r["cells"] for r in rows)
        burned = sum(r["burned"] for r in rows)
        fsum = sum(r["forecast_mean"] * r["cells"] for r in rows if r["cells"])
        out.append(
            {
                **{k: rows[0][k] for k in ("bin", "lo", "hi")},
                "cells": n,
                "burned": burned,
                "forecast_mean": fsum / n if n else None,
                "observed_frequency": burned / n if n else None,
            }
        )
    return out


def reliability_markdown(rows: list[dict[str, Any]]) -> str:
    """A reliability table as markdown: bin, cells, mean forecast, observed frequency."""

    def f(v):
        return "–" if v is None else f"{v:.3f}"

    lines = [
        "| Forecast bin | Cells | Mean forecast | Observed burned frequency |",
        "|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r['bin']} | {r['cells']:,} | {f(r['forecast_mean'])} | "
            f"{f(r['observed_frequency'])} |"
        )
    return "\n".join(lines)


def dice(a, b) -> float:
    """Sørensen-Dice of two masks, as :func:`simfire.replay.skill` (1 when both are empty)."""
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    n = int(a.sum()) + int(b.sum())
    return 2 * int((a & b).sum()) / n if n else 1.0


def burnable_fuel(fuel: np.ndarray) -> np.ndarray:
    """Cells whose fuel model can burn (the engine's fuel table: any fuel load), as a mask.
    Unknown codes and the non-burnable models (FBFM40 91-99: urban, snow, agriculture,
    water, barren) are False."""
    from simfire._core import fuel_models

    table = np.zeros(256, bool)
    for m in fuel_models():
        table[m["number"]] = m["burnable"]
    return table[np.asarray(fuel, dtype=np.uint8)]


def replay_domain(fuel: np.ndarray, start_cells: np.ndarray) -> np.ndarray:
    """The scoring domain of a replay: every cell of the simulation grid whose fuel can burn
    (:func:`burnable_fuel`), except the cells the run started from (``start_cells``,
    :attr:`simfire.replay.ReplayResult.start_cells`: the ignition cell, or the seed perimeter
    of a perimeter start), which every run and the observation share. It depends on the
    landscape and the fire, not on the weather or any run's outcome."""
    return burnable_fuel(fuel) & ~np.asarray(start_cells, bool)


def domain_values(grid: np.ndarray, domain: np.ndarray) -> np.ndarray:
    """``grid``'s values on the domain's cells, flattened (row-major)."""
    return np.asarray(grid)[np.asarray(domain, bool)]


def score_periods(
    prob: Sequence[np.ndarray],
    det: Sequence[np.ndarray],
    observed: Sequence[np.ndarray],
    domain: np.ndarray,
) -> dict[str, Any]:
    """Probabilistic scores of a forecast over several scored times, pooled: each time's
    domain cells count as separate forecasts (``prob[i]`` against ``observed[i]``), and the
    deterministic run's burned masks ``det[i]`` are the 0/1 reference. Returns the Brier
    score of each, the Brier skill score against the deterministic run, both AUCs, the
    reliability table, the domain's size and its observed burned share."""
    if not (len(prob) == len(det) == len(observed)) or not prob:
        raise ValueError("need the same number (>= 1) of forecasts, runs and observations")
    p = np.concatenate([domain_values(a, domain) for a in prob]).astype(np.float64)
    d = np.concatenate([domain_values(a, domain) for a in det]).astype(np.float64)
    o = np.concatenate([domain_values(a, domain) for a in observed]).astype(bool)
    bs, bs_det = brier(p, o), brier(d, o)
    return {
        "times": len(prob),
        "domain_cells": int(np.asarray(domain, bool).sum()),
        "observed_share": float(o.mean()),
        "brier": bs,
        "brier_det": bs_det,
        "brier_skill": brier_skill(bs, bs_det),
        "auc": roc_auc(p, o),
        "auc_det": roc_auc(d, o),
        "reliability": reliability(p, o),
    }
