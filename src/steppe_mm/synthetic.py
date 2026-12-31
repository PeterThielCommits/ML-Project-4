"""Seeded order-by-order sessions with persistent, regime-dependent flow."""

from __future__ import annotations

import argparse
from collections import deque
from itertools import islice
from numbers import Integral
from pathlib import Path

import numpy as np

ADD, CANCEL, DELETE, EXECUTE, REPLACE = range(5)


def make_tape(
    seed: int, events: int = 20_000, *, initial_mid: int = 10_000, tick_size: int = 1
) -> np.ndarray:
    """Generate exactly `events` rows, with prices in caller-defined integer units."""
    if not all(isinstance(x, Integral) for x in (events, initial_mid, tick_size)):
        raise ValueError("events, initial_mid and tick_size must be integers")
    if (
        events < 8
        or tick_size < 1
        or initial_mid < 32 * tick_size
        or initial_mid % tick_size
        or initial_mid + 32 * tick_size > np.iinfo(np.int64).max
    ):
        raise ValueError(
            "use at least eight events and a tick-aligned midpoint with price headroom"
        )
    rows = islice(_stream(seed, int(initial_mid), int(tick_size)), events)
    return np.fromiter(rows, dtype=np.dtype((np.int64, 7)), count=events)


def _stream(seed, initial_mid, tick):
    rng = np.random.default_rng(seed)
    mid = initial_mid
    timestamp = 0
    next_id = 1
    orders = {1: {}, -1: {}}

    def add(side, price, size):
        nonlocal next_id
        level = orders[side].setdefault(price, deque())
        level.append((next_id, size))
        next_id += 1
        return timestamp, ADD, side, price, size, next_id - 1, 0

    def refresh_book():
        desired = {side: {mid - side * tick * offset for offset in range(1, 4)} for side in (1, -1)}
        for side in (1, -1):
            for price in sorted(orders[side].keys() - desired[side]):
                for order_id, _ in orders[side].pop(price):
                    yield timestamp, DELETE, 0, 0, 0, order_id, 0
        for side in (1, -1):
            for price in sorted(desired[side]):
                if not orders[side].get(price):
                    yield add(side, price, int(rng.integers(2, 6)))

    yield from refresh_book()
    pressure = 1
    while True:
        timestamp += int(rng.integers(40_000, 400_001))
        if rng.random() < 0.025:
            pressure = -pressure
        if rng.random() < 0.06:
            direction = pressure if rng.random() < 0.72 else -pressure
            mid = min(initial_mid + 24 * tick, max(initial_mid - 24 * tick, mid + direction * tick))
            yield from refresh_book()

        side = -pressure if rng.random() < 0.68 else pressure
        price = max(orders[side]) if side == 1 else min(orders[side])
        level = orders[side][price]
        action = rng.random()
        if action < 0.28 and len(level) < 5:
            yield add(side, price, int(rng.integers(1, 5)))
            continue
        order_id, size = level[0]
        if action < 0.40:
            # Remove the newest order to create queue churn independent of executions.
            order_id, _ = level.pop()
            event = (timestamp, DELETE, 0, 0, 0, order_id, 0)
        else:
            qty = min(size, int(rng.integers(1, 5)))
            if qty == size:
                level.popleft()
            else:
                level[0] = (order_id, size - qty)
            event = (timestamp, EXECUTE, 0, 0, qty, order_id, 0)
        if not level:
            del orders[side][price]
        yield event
        if price not in orders[side]:
            yield add(side, price, int(rng.integers(2, 7)))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", default=7, type=int)
    parser.add_argument("--events", default=20_000, type=int)
    parser.add_argument("--initial-mid", default=10_000, type=int)
    parser.add_argument("--tick-size", default=1, type=int)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.save(
        args.output,
        make_tape(args.seed, args.events, initial_mid=args.initial_mid, tick_size=args.tick_size),
        allow_pickle=False,
    )


if __name__ == "__main__":
    main()
