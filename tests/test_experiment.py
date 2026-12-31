import hashlib
import json

import numpy as np
import pytest

from steppe_mm.experiment import Training, load_sessions, main
from steppe_mm.metrics import EpisodeAccounting, paired_difference, summarize


def _result(accounting, closeout):
    return accounting.result(
        liquidated_equity=closeout,
        final_inventory=2,
        fill_events=3,
        traded_shares=4,
        fees=0.2,
        rejected_quotes=1,
    )


def test_equity_accounting_keeps_mark_and_closeout_distinct():
    accounting = EpisodeAccounting(initial_equity=100.0)
    for equity, inventory in [(103.0, 1), (98.0, -3), (100.0, 2)]:
        accounting.record(equity, inventory, -1.0)
    result = _result(accounting, 97.0)
    assert result["decisions"] == 3
    assert result["reward"] == -3.0
    assert result["marked_pnl"] == 0.0
    assert result["liquidated_pnl"] == -3.0
    assert result["marked_max_drawdown"] == 5.0
    assert result["decision_pnl_mean_over_sd"] == pytest.approx(0.0)
    assert result["mean_abs_inventory"] == 2.0
    assert result["max_abs_inventory"] == 3
    assert _result(accounting, None)["liquidated_pnl"] is None


def test_paired_comparison_excludes_failed_liquidations():
    account = EpisodeAccounting(initial_equity=0.0)
    account.record(0.0, 0, 0.0)
    baseline = [_result(account, 1.0), _result(account, 0.0), _result(account, -5.0)]
    candidate = [_result(account, 2.0), _result(account, 3.0), _result(account, None)]
    assert summarize(candidate)["liquidation_failures"] == 1
    assert summarize(candidate)["mean_liquidated_pnl"] == 2.5
    difference = paired_difference(candidate, baseline, 10)
    assert difference["paired_sessions"] == 2
    assert difference["excluded_sessions"] == 1
    assert difference["mean_pnl_difference"] == 2.0
    assert difference["bootstrap_95_percent_interval"] == [1.0, 3.0]
    assert candidate[1]["decision_pnl_mean_over_sd"] is None


def test_duplicate_historical_tapes_are_rejected_by_content(tmp_path):
    first = tmp_path / "01.npy"
    second = tmp_path / "02.npy"
    tape = np.arange(14, dtype=np.int64).reshape(2, 7)
    np.save(first, tape)
    np.save(second, np.asfortranarray(tape))
    with pytest.raises(ValueError, match="duplicate normalized tape"):
        load_sessions(
            [first],
            [second],
            seed=0,
            train_count=1,
            test_count=1,
            events=100,
            tick_size=1,
        )


def test_ppo_batches_divide_atomic_rollouts():
    with pytest.raises(ValueError, match="divide rollout steps"):
        Training(rollout_steps=64, batch_size=12)


def test_smoke_trains_evaluates_and_saves_loadable_checkpoint(tmp_path):
    sb3 = pytest.importorskip("stable_baselines3")
    checkpoint = tmp_path / "ppo.zip"
    assert (
        main(
            [
                "--output",
                str(tmp_path),
                "--seed",
                "11",
                "--train-sessions",
                "2",
                "--test-sessions",
                "2",
                "--events",
                "600",
                "--total-steps",
                "64",
                "--rollout-steps",
                "32",
                "--batch-size",
                "16",
                "--epochs",
                "2",
                "--initial-mid",
                "20000",
                "--eval-latency-ns",
                "0",
                "100000",
            ]
        )
        == 0
    )
    report = json.loads((tmp_path / "report.json").read_text())
    assert report["checkpoint"]["sha256"] == hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    model = sb3.PPO.load(checkpoint, device="cpu")
    assert model.num_timesteps == report["training"]["actual_steps"] == 64
    training = report["data"]["train"]
    testing = report["data"]["test"]
    assert {row["sha256_normalized_events"] for row in training}.isdisjoint(
        row["sha256_normalized_events"] for row in testing
    )
    assert all(row["synthetic_initial_mid"] == 20_000 for row in training + testing)
    assert [scenario["latency_ns"] for scenario in report["scenarios"]] == [0, 100_000]
    test_ids = [row["session"] for row in testing]
    for scenario in report["scenarios"]:
        policies = scenario["policies"]
        assert set(policies) == {"no_quotes", "fixed_touch", "inventory_skew", "ppo"}
        for policy in policies.values():
            assert [row["session"] for row in policy["sessions"]] == test_ids
        control = policies["no_quotes"]["summary"]
        assert control["total_fill_events"] == 0
        assert control["liquidation_failures"] == 0
        assert control["mean_liquidated_pnl"] == 0.0
