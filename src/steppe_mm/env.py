"""Gymnasium decisions over continuous C++ order book replay."""

from __future__ import annotations

import math
from collections.abc import Sequence
from numbers import Integral

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from ._native import Engine


class MarketMakingEnv(gym.Env):
    """Choose one passive offset per side at each event-count decision boundary.

    Actions 0 through 4 quote that many ticks behind the recorded touch.
    Action 5 cancels the corresponding side. No feasibility information from
    later events is available at the decision boundary.
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        tapes: Sequence[np.ndarray],
        *,
        decision_events: int = 20,
        latency_ns: int = 0,
        quote_size: int = 1,
        inventory_limit: int = 10,
        tick_size: int = 1,
        maker_fee: float = 0.0,
        inventory_penalty: float = 0.01,
        liquidation_fee: float = 0.0,
        start_ns: int | None = None,
        end_ns: int | None = None,
    ):
        super().__init__()
        if len(tapes) == 0:
            raise ValueError("at least one event tape is required")
        self.tapes = tuple(tapes)
        for tape in self.tapes:
            if (
                not isinstance(tape, np.ndarray)
                or tape.dtype != np.int64
                or tape.ndim != 2
                or tape.shape[1] != 7
                or not tape.flags.c_contiguous
                or len(tape) < 3
            ):
                raise ValueError(
                    "each tape must be a contiguous int64 array of shape (N, 7), N >= 3"
                )

        quantities = (decision_events, latency_ns, quote_size, inventory_limit, tick_size)
        if any(not isinstance(value, Integral) for value in quantities):
            raise ValueError("event cadence, latency, sizes, and tick must be integers")
        if min(decision_events, quote_size, inventory_limit, tick_size) < 1 or latency_ns < 0:
            raise ValueError(
                "positive event cadence, sizes and tick, and nonnegative latency required"
            )
        if not all(math.isfinite(x) for x in (maker_fee, inventory_penalty, liquidation_fee)):
            raise ValueError("fees and penalty must be finite")
        if min(inventory_penalty, liquidation_fee) < 0:
            raise ValueError("inventory penalty and liquidation fee must be nonnegative")
        for bound in (start_ns, end_ns):
            if bound is not None and (
                not isinstance(bound, Integral) or not 0 <= bound <= np.iinfo(np.int64).max
            ):
                raise ValueError("window timestamps must be nonnegative signed 64-bit integers")
        if start_ns is not None and end_ns is not None and start_ns >= end_ns:
            raise ValueError("start_ns must precede end_ns")

        self.decision_events = int(decision_events)
        self.latency_ns = int(latency_ns)
        self.quote_size = int(quote_size)
        self.inventory_limit = int(inventory_limit)
        self.tick_size = int(tick_size)
        self.maker_fee = maker_fee
        self.inventory_penalty = inventory_penalty
        self.liquidation_fee = liquidation_fee
        self.start_ns = start_ns
        self.end_ns = end_ns

        self.action_space = spaces.MultiDiscrete([6, 6])
        self.observation_space = spaces.Box(low=-1.0, high=1.0, shape=(11,), dtype=np.float32)
        self._tape_index = None
        self._done = True

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        self._done = True
        index = (options or {}).get("tape_index")
        if index is None:
            index = int(self.np_random.integers(len(self.tapes)))
        if not isinstance(index, Integral) or not 0 <= index < len(self.tapes):
            raise ValueError("tape_index must select an available tape")
        tape = self.tapes[index]
        first = 0 if self.start_ns is None else int(tape[:, 0].searchsorted(self.start_ns, "right"))
        self._stop = (
            len(tape) if self.end_ns is None else int(tape[:, 0].searchsorted(self.end_ns, "right"))
        )
        if first >= self._stop:
            raise ValueError("the episode window contains no actionable events")

        if index == self._tape_index:
            self._engine.reset(first)
        else:
            self._engine = Engine(
                tape, self.latency_ns, self.quote_size, self.inventory_limit, self.maker_fee, first
            )
            self._tape_index = index

        state = self._engine.state()
        while not self._two_sided(state) and state["index"] < self._stop:
            self._engine.advance_to(state["index"] + 1)
            state = self._engine.state()
        if state["index"] >= self._stop:
            raise ValueError("the episode needs a two-sided book before its final event")

        self._mid = (state["bid"] + state["ask"]) / 2
        self._marked = 0.0
        self._state = state
        self._done = False
        return self._observation(state, 0.0), self._info(state)

    def step(self, action):
        if self._done:
            raise RuntimeError("reset the environment before calling step")
        action = np.asarray(action)
        if not np.issubdtype(action.dtype, np.integer) or not self.action_space.contains(action):
            raise ValueError("action must contain two integer offsets in [0, 5]")

        state = self._state
        bid = state["bid"] - int(action[0]) * self.tick_size
        ask = state["ask"] + int(action[1]) * self.tick_size
        valid_touch = self._two_sided(state)
        submitted_at = max(state["timestamp"], self.start_ns or 0)
        self._engine.quote(
            bid if valid_touch and action[0] < 5 and bid > 0 else None,
            ask if valid_touch and action[1] < 5 and ask <= np.iinfo(np.int64).max else None,
            submitted_at,
        )
        target = min(state["index"] + self.decision_events, self._stop)
        self._engine.advance_to(target)
        state = self._engine.state()
        prior_mid = self._mid
        if self._two_sided(state):
            self._mid = (state["bid"] + state["ask"]) / 2
        self._state = state
        self._done = target == self._stop

        info = self._info(state)
        valuation = info["equity"]
        if self._done and info["liquidated_equity"] is not None:
            valuation = info["liquidated_equity"]
        reward = (valuation - self._marked) / self.tick_size
        reward -= self.inventory_penalty * state["inventory"] ** 2
        self._marked = info["equity"]
        return self._observation(state, self._mid - prior_mid), reward, self._done, False, info

    @staticmethod
    def _two_sided(state):
        return 0 < state["bid"] < state["ask"]

    def _observation(self, state, move):
        bid_size = state["bid_size"]
        ask_size = state["ask_size"]
        if self._two_sided(state):
            spread = state["ask"] - state["bid"]
            bid_offset = state["bid"] - state["active_bid"]
            ask_offset = state["active_ask"] - state["ask"]
        else:
            spread = bid_offset = ask_offset = 0

        def queue_signal(side):
            ahead = state[f"{side}_queue"]
            return math.tanh(ahead / (8 * self.quote_size)) if state[f"active_{side}"] else 0.0

        return np.array(
            [
                state["inventory"] / self.inventory_limit,
                math.tanh(spread / (4 * self.tick_size)),
                (bid_size - ask_size) / max(1, bid_size + ask_size),
                math.tanh(move / (4 * self.tick_size)),
                queue_signal("bid"),
                queue_signal("ask"),
                math.tanh(bid_offset / (4 * self.tick_size)) if state["active_bid"] else 0.0,
                math.tanh(ask_offset / (4 * self.tick_size)) if state["active_ask"] else 0.0,
                float(bool(state["active_bid"])),
                float(bool(state["active_ask"])),
                float(self._two_sided(state)),
            ],
            dtype=np.float32,
        )

    def _info(self, state):
        inventory = state["inventory"]
        liquidated = None
        if self._done:
            closeout = self._engine.liquidation_value()
            if closeout is not None:
                liquidated = state["cash"] + closeout - self.liquidation_fee * abs(inventory)
        return {
            **state,
            "mid": self._mid,
            "equity": state["cash"] + inventory * self._mid,
            "liquidated_equity": liquidated,
        }
