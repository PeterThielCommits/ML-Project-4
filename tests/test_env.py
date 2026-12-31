import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from steppe_mm.env import MarketMakingEnv
from steppe_mm.synthetic import make_tape


def _tape():
    return np.array(
        [
            [1, 0, 1, 100, 1, 1, 0],
            [2, 0, -1, 102, 2, 2, 0],
            [3, 0, 1, 100, 2, 3, 0],
            [4, 3, 0, 0, 1, 1, 0],
            [5, 3, 0, 0, 1, 3, 0],
            [6, 0, 1, 100, 2, 4, 0],
        ],
        dtype=np.int64,
    )


def test_fixed_quote_preserves_priority_and_terminal_accounting():
    env = MarketMakingEnv(
        [_tape()], decision_events=1, maker_fee=0.25, inventory_penalty=0, liquidation_fee=0.5
    )
    _, info = env.reset(seed=0)
    assert info["index"] == 2
    actions = [[0, 5], [0, 5], [0, 5], [5, 5]]
    total = 0.0
    for action in actions:
        observation, reward, terminated, truncated, info = env.step(np.array(action))
        total += reward
        assert env.observation_space.contains(observation)
    assert terminated and not truncated
    assert info["inventory"] == 1
    assert info["volume"] == 1
    assert info["equity"] == pytest.approx(0.75)
    assert info["liquidated_equity"] == pytest.approx(-0.75)
    assert total == pytest.approx(-0.75)
    with pytest.raises(RuntimeError, match="reset"):
        env.step(np.array([5, 5]))


def test_episode_window_replays_prefix_without_trading():
    env = MarketMakingEnv([_tape()], start_ns=4, end_ns=5)
    _, info = env.reset(options={"tape_index": 0})
    assert info["index"] == 4
    assert info["inventory"] == 0
    _, _, terminated, _, info = env.step(np.array([5, 5]))
    assert terminated and info["timestamp"] == 5


def test_seeded_generation_is_valid_and_gym_contract_holds():
    tape = make_tape(41, 1200, initial_mid=10_000, tick_size=5)
    assert tape.shape == (1200, 7)
    assert np.array_equal(tape, make_tape(41, 1200, initial_mid=10_000, tick_size=5))
    assert not np.array_equal(tape, make_tape(42, 1200, initial_mid=10_000, tick_size=5))
    assert np.all(np.diff(tape[:, 0]) >= 0)
    assert np.all(tape[:, 3] % 5 == 0)
    check_env(MarketMakingEnv([tape], tick_size=5), skip_render_check=True)


def test_first_window_quote_latency_starts_at_window_boundary():
    tape = np.array(
        [
            [1, 0, 1, 100, 1, 1, 0],
            [2, 0, -1, 102, 2, 2, 0],
            [90, 0, 1, 99, 2, 3, 0],
            [102, 2, 0, 0, 0, 1, 0],
            [105, 3, 0, 0, 1, 3, 0],
            [115, 0, 1, 99, 1, 4, 0],
        ],
        dtype=np.int64,
    )
    env = MarketMakingEnv([tape], start_ns=100, latency_ns=10)
    _, info = env.reset()
    assert info["timestamp"] == 90
    _, _, terminated, _, info = env.step(np.array([0, 5]))
    assert terminated
    assert info["fills"] == 0
