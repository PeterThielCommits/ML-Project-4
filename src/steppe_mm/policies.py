"""Passive quoting policies for the replay action grid."""

from dataclasses import dataclass
from math import ceil, isfinite, log1p

import numpy as np

DISABLED_OFFSET = 5


@dataclass(frozen=True)
class AvellanedaStoikovConfig:
    """Fixed parameters for an event-time Avellaneda–Stoikov approximation."""

    risk_aversion: float = 0.1
    arrival_decay: float = 0.75
    variance_alpha: float = 0.1
    horizon_decisions: int = 10

    def __post_init__(self) -> None:
        if any(
            not isfinite(x) or x <= 0
            for x in (self.risk_aversion, self.arrival_decay, self.variance_alpha)
        ):
            raise ValueError("risk aversion, arrival decay, and variance alpha must be positive")
        if self.variance_alpha > 1 or self.horizon_decisions < 1:
            raise ValueError("variance alpha must be <= 1 and horizon must be positive")


class AvellanedaStoikov:
    """Estimate variance from observed midpoint moves, resetting on each tape."""

    def __init__(self, config: AvellanedaStoikovConfig, tick_size: int, inventory_limit: int):
        self.config = config
        self.tick_size = tick_size
        self.inventory_limit = inventory_limit
        self.previous_mid: float | None = None
        self.variance = 0.0
        self.base_width = log1p(config.risk_aversion / config.arrival_decay) / config.risk_aversion

    def __call__(self, _observation: np.ndarray, info: dict) -> np.ndarray:
        bid, ask = info["bid"], info["ask"]
        if not 0 < bid < ask:
            self.previous_mid = None
            return np.full(2, DISABLED_OFFSET, dtype=np.int64)

        mid = (bid + ask) / 2
        if self.previous_mid is not None:
            change = (mid - self.previous_mid) / self.tick_size
            alpha = self.config.variance_alpha
            self.variance = (1 - alpha) * self.variance + alpha * change**2
        self.previous_mid = mid

        q = info["inventory"]
        risk = self.config.risk_aversion * self.variance * self.config.horizon_decisions
        half_spread = self.base_width + risk / 2
        reservation_shift = -q * risk
        market_half_spread = (ask - bid) / (2 * self.tick_size)
        bid_offset = self._offset(half_spread - reservation_shift - market_half_spread)
        ask_offset = self._offset(half_spread + reservation_shift - market_half_spread)
        return np.array(
            [
                bid_offset if q < self.inventory_limit else DISABLED_OFFSET,
                ask_offset if q > -self.inventory_limit else DISABLED_OFFSET,
            ],
            dtype=np.int64,
        )

    @staticmethod
    def _offset(ticks_behind_touch: float) -> int:
        if ticks_behind_touch >= DISABLED_OFFSET:
            return DISABLED_OFFSET
        return max(0, ceil(ticks_behind_touch))
