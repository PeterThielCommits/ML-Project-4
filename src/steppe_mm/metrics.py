"""Decision-level accounting and held-out session comparisons."""

from dataclasses import dataclass
from math import sqrt
from typing import TypedDict

import numpy as np


class EpisodeResult(TypedDict):
    decisions: int
    marked_pnl: float
    liquidated_pnl: float | None
    marked_max_drawdown: float
    decision_pnl_mean_over_sd: float | None
    mean_abs_inventory: float
    max_abs_inventory: int
    final_inventory: int
    fill_events: int
    traded_shares: int
    fees: float
    rejected_quotes: int
    reward: float


@dataclass
class EpisodeAccounting:
    """Accumulate decision statistics without storing a full equity curve."""

    initial_equity: float
    decisions: int = 0
    pnl: float = 0.0
    peak_pnl: float = 0.0
    drawdown: float = 0.0
    mean_change: float = 0.0
    squared_deviation: float = 0.0
    absolute_inventory: int = 0
    peak_inventory: int = 0
    reward: float = 0.0

    def record(self, equity: float, inventory: int, reward: float) -> None:
        pnl = equity - self.initial_equity
        change = pnl - self.pnl
        self.decisions += 1
        deviation = change - self.mean_change
        self.mean_change += deviation / self.decisions
        self.squared_deviation += deviation * (change - self.mean_change)
        self.pnl = pnl
        self.peak_pnl = max(self.peak_pnl, pnl)
        self.drawdown = max(self.drawdown, self.peak_pnl - pnl)
        self.absolute_inventory += abs(inventory)
        self.peak_inventory = max(self.peak_inventory, abs(inventory))
        self.reward += reward

    def result(
        self,
        *,
        liquidated_equity: float | None,
        final_inventory: int,
        fill_events: int,
        traded_shares: int,
        fees: float,
        rejected_quotes: int,
    ) -> EpisodeResult:
        ratio = None
        if self.decisions > 1 and self.squared_deviation > 0.0:
            std = sqrt(self.squared_deviation / (self.decisions - 1))
            ratio = self.mean_change / std
        liquidated_pnl = (
            float(liquidated_equity) - self.initial_equity
            if liquidated_equity is not None
            else None
        )
        return {
            "decisions": self.decisions,
            "marked_pnl": self.pnl,
            "liquidated_pnl": liquidated_pnl,
            "marked_max_drawdown": self.drawdown,
            "decision_pnl_mean_over_sd": ratio,
            "mean_abs_inventory": self.absolute_inventory / max(1, self.decisions),
            "max_abs_inventory": self.peak_inventory,
            "final_inventory": final_inventory,
            "fill_events": fill_events,
            "traded_shares": traded_shares,
            "fees": fees,
            "rejected_quotes": rejected_quotes,
            "reward": self.reward,
        }


def summarize(episodes: list[EpisodeResult]) -> dict[str, int | float | None]:
    liquidated = [row["liquidated_pnl"] for row in episodes if row["liquidated_pnl"] is not None]
    scores = [
        row["decision_pnl_mean_over_sd"]
        for row in episodes
        if row["decision_pnl_mean_over_sd"] is not None
    ]
    return {
        "sessions": len(episodes),
        "liquidation_failures": len(episodes) - len(liquidated),
        "mean_liquidated_pnl": float(np.mean(liquidated)) if liquidated else None,
        "mean_marked_pnl": float(np.mean([row["marked_pnl"] for row in episodes])),
        "mean_marked_max_drawdown": float(
            np.mean([row["marked_max_drawdown"] for row in episodes])
        ),
        "mean_decision_pnl_mean_over_sd": float(np.mean(scores)) if scores else None,
        "mean_abs_inventory": float(np.mean([row["mean_abs_inventory"] for row in episodes])),
        "max_abs_inventory": max(row["max_abs_inventory"] for row in episodes),
        "total_fill_events": sum(row["fill_events"] for row in episodes),
        "total_traded_shares": sum(row["traded_shares"] for row in episodes),
        "total_rejected_quotes": sum(row["rejected_quotes"] for row in episodes),
    }


def paired_difference(
    candidate: list[EpisodeResult], baseline: list[EpisodeResult], seed: int
) -> dict[str, int | float | list[float] | None]:
    """Resample sessions, retaining the policy pairing and excluding failed closeouts."""
    deltas = []
    for candidate_row, baseline_row in zip(candidate, baseline, strict=True):
        observed = candidate_row["liquidated_pnl"]
        reference = baseline_row["liquidated_pnl"]
        if observed is not None and reference is not None:
            deltas.append(observed - reference)
    n = len(deltas)
    interval = None
    if n >= 2:
        rng = np.random.default_rng(seed)
        values = np.asarray(deltas)
        estimates = [float(np.mean(rng.choice(values, size=n))) for _ in range(2000)]
        interval = np.quantile(estimates, [0.025, 0.975]).tolist()
    return {
        "paired_sessions": n,
        "excluded_sessions": len(candidate) - n,
        "mean_pnl_difference": float(np.mean(deltas)) if n else None,
        "bootstrap_95_percent_interval": interval,
    }
