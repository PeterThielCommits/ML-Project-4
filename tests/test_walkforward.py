import hashlib
import json

import numpy as np
import pytest

from steppe_mm.policies import AvellanedaStoikov, AvellanedaStoikovConfig
from steppe_mm.synthetic import make_tape
from steppe_mm.walkforward import _aggregate_latency, load_manifest, main


def _manifest(tmp_path):
    path = tmp_path / "dataset.json"
    manifest = {"schema_version": 1, "symbol": "TEST", "tick_size": 1, "sessions": []}
    for day in (1, 2, 3):
        tape = make_tape(day, 320)
        name = f"{day}.npy"
        np.save(tmp_path / name, tape, allow_pickle=False)
        manifest["sessions"].append(
            {
                "date": f"2024-04-0{day}",
                "source": f"test generator seed {day}",
                "tape": name,
                "sha256_normalized_events": hashlib.sha256(
                    tape.astype("<i8").tobytes()
                ).hexdigest(),
            }
        )
    path.write_text(json.dumps(manifest), encoding="utf-8")
    return path, manifest


def test_manifest_checks_dates_and_tape_identity(tmp_path):
    path, manifest = _manifest(tmp_path)
    assert len(load_manifest(path).sessions) == 3
    manifest["sessions"][2]["date"] = manifest["sessions"][1]["date"]
    path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="strictly increasing"):
        load_manifest(path)
    manifest["sessions"][2]["date"] = "2024-04-03"
    manifest["sessions"][2]["sha256_normalized_events"] = "0" * 64
    path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256 differs"):
        load_manifest(path)
    manifest["sessions"][2].update(
        tape=manifest["sessions"][1]["tape"],
        sha256_normalized_events=manifest["sessions"][1]["sha256_normalized_events"],
    )
    path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate normalized tape"):
        load_manifest(path)


def test_volatility_baseline_widens_inventory_increasing_side_causally():
    policy = AvellanedaStoikov(AvellanedaStoikovConfig(), tick_size=1, inventory_limit=5)
    info = {"bid": 99, "ask": 101, "inventory": 3}
    assert policy(np.empty(0), info).tolist() == [1, 1]
    shifted = {**info, "bid": 102, "ask": 104}
    assert policy(np.empty(0), shifted).tolist() == [4, 0]
    assert policy(np.empty(0), {**shifted, "inventory": 5}).tolist()[0] == 5
    assert policy(np.empty(0), {**shifted, "bid": 0}).tolist() == [5, 5]
    fresh = AvellanedaStoikov(AvellanedaStoikovConfig(), tick_size=1, inventory_limit=5)
    assert fresh(np.empty(0), shifted).tolist() == [1, 1]


def test_paired_summary_weights_dates_and_shares_closeout_sample_across_seeds():
    def row(pnl):
        return {
            "liquidated_pnl": pnl,
            "reward": 2,
            "mean_abs_inventory": 1,
            "marked_max_drawdown": 4,
            "fill_events": 5,
        }

    summary = _aggregate_latency(
        0,
        {
            "first": {"ppo": {1: row(2), 2: row(6)}, "baseline": {1: row(1), 2: row(1)}},
            "second": {"ppo": {1: row(9), 2: row(None)}, "baseline": {1: row(5), 2: row(5)}},
        },
        (1, 2),
    )
    assert summary["policies"]["ppo"]["mean_daily_liquidated_pnl"] == 4
    assert summary["policies"]["ppo"]["excluded_dates"] == 1
    assert summary["ppo_minus_baselines"]["baseline"] == {
        "paired_dates": 1,
        "excluded_dates": 1,
        "mean_daily_pnl_difference": 3,
        "positive_differences": 1,
        "mean_daily_pnl_difference_by_seed": {"1": 1, "2": 5},
    }


def test_walkforward_runs_expanding_folds_and_retains_checkpoints(tmp_path):
    pytest.importorskip("stable_baselines3")
    path, _ = _manifest(tmp_path)
    output = tmp_path / "study"
    argv = [
        str(path),
        "--output",
        str(output),
        "--min-train-dates",
        "1",
        "--seeds",
        "17",
        "42",
        "--total-steps",
        "32",
        "--rollout-steps",
        "32",
        "--batch-size",
        "16",
        "--epochs",
        "1",
        "--eval-latency-ns",
        "0",
    ]
    assert main(argv) == 0
    report = json.loads((output / "study.json").read_text())
    assert [row["train_dates"] for row in report["folds"]] == [
        ["2024-04-01"],
        ["2024-04-01", "2024-04-02"],
    ]
    assert [d["date"] for d in report["scenarios"][0]["dates"]] == ["2024-04-02", "2024-04-03"]
    assert report["scenarios"][0]["policies"]["no_quotes"]["mean_daily_fill_events"] == 0
    for fold in report["folds"]:
        assert [run["seed"] for run in fold["runs"]] == [17, 42]
        for run in fold["runs"]:
            run_path = output / run["report"]
            detail = json.loads(run_path.read_text())
            assert [row["session"] for row in detail["data"]["train"]] == fold["train_dates"]
            assert detail["data"]["test"][0]["session"] == fold["test_date"]
            assert "avellaneda_stoikov" in detail["scenarios"][0]["policies"]
            assert (
                hashlib.sha256(run_path.with_name("ppo.zip").read_bytes()).hexdigest()
                == (run["checkpoint_sha256"])
            )
    with pytest.raises(SystemExit, match="2"):
        main(argv)


def test_failed_fold_does_not_publish_partial_study(tmp_path, monkeypatch):
    path, _ = _manifest(tmp_path)
    output = tmp_path / "study"

    def fail_after_writing_staged_artifact(*args, output, **kwargs):
        output.mkdir(parents=True)
        (output / "report.json").write_text("{", encoding="utf-8")
        raise OSError("interrupted fold")

    monkeypatch.setattr("steppe_mm.walkforward.run_experiment", fail_after_writing_staged_artifact)
    with pytest.raises(SystemExit, match="2"):
        main([str(path), "--output", str(output)])
    assert not output.exists()
    assert not list(tmp_path.glob(".study-*"))
