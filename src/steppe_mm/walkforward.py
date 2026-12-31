"""Evaluate PPO on strictly later dates with expanding training windows."""

import argparse
import hashlib
import json
from dataclasses import asdict, dataclass, replace
from datetime import date
from pathlib import Path
from statistics import fmean
from tempfile import TemporaryDirectory

from .experiment import Replay, Session, Training, load_tape, run_experiment
from .policies import AvellanedaStoikovConfig


@dataclass(frozen=True)
class DatedSession:
    date: date
    session: Session
    source: str


@dataclass(frozen=True)
class Dataset:
    symbol: str
    tick_size: int
    sessions: tuple[DatedSession, ...]
    manifest_sha256: str


def load_manifest(path: Path) -> Dataset:
    """Check date order, declared provenance, and normalized tape digests."""
    payload = path.read_bytes()
    manifest = json.loads(payload)
    if not isinstance(manifest, dict) or manifest.get("schema_version") != 1:
        raise ValueError("expected a dataset manifest with schema_version 1")
    symbol = manifest.get("symbol")
    tick_size = manifest.get("tick_size")
    rows = manifest.get("sessions")
    if not isinstance(symbol, str) or not symbol.strip():
        raise ValueError("the manifest must identify its symbol")
    if type(tick_size) is not int or tick_size < 1:
        raise ValueError("the manifest must specify a positive integer tick_size")
    if not isinstance(rows, list) or len(rows) < 2:
        raise ValueError("the manifest needs at least two dated sessions")

    previous = date.min
    seen_digests = set()
    sessions = []
    for index, row in enumerate(rows, 1):
        try:
            day = date.fromisoformat(row["date"])
            if day.isoformat() != row["date"]:
                raise ValueError("date must use YYYY-MM-DD")
            tape_path = Path(row["tape"])
            source = row["source"]
            digest = row["sha256_normalized_events"]
            if not isinstance(source, str) or not source.strip():
                raise ValueError("expected a source reference")
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"invalid manifest session {index}: {error}") from error
        if day <= previous:
            raise ValueError("manifest session dates must be strictly increasing")
        previous = day

        session = load_tape(path.parent / tape_path, day.isoformat())
        if session.digest != digest:
            raise ValueError(f"{day}: normalized tape SHA-256 differs from the manifest")
        if session.digest in seen_digests:
            raise ValueError(f"{day}: duplicate normalized tape content")
        seen_digests.add(session.digest)
        sessions.append(DatedSession(day, session, source))

    return Dataset(symbol, tick_size, tuple(sessions), hashlib.sha256(payload).hexdigest())


def _mean_or_none(values):
    return fmean(values) if values else None


def _aggregate_latency(latency: int, observations: dict, seeds: tuple[int, ...]) -> dict:
    """Treat each held-out date as one paired observation across training seeds."""
    daily = []
    for day, policies in observations.items():
        rows = {}
        for policy, by_seed in policies.items():
            pnl = [by_seed[seed]["liquidated_pnl"] for seed in seeds]
            rows[policy] = {
                "liquidated_pnl_by_seed": dict(zip(map(str, seeds), pnl, strict=True)),
                "mean_liquidated_pnl": fmean(pnl) if None not in pnl else None,
                "mean_reward": fmean(row["reward"] for row in by_seed.values()),
                "mean_abs_inventory": fmean(row["mean_abs_inventory"] for row in by_seed.values()),
                "mean_marked_max_drawdown": fmean(
                    row["marked_max_drawdown"] for row in by_seed.values()
                ),
                "mean_fill_events": fmean(row["fill_events"] for row in by_seed.values()),
            }
        daily.append({"date": day, "policies": rows})

    policy_names = daily[0]["policies"]
    summary = {}
    for policy in policy_names:
        rows = [day["policies"][policy] for day in daily]
        closeouts = [
            row["mean_liquidated_pnl"] for row in rows if row["mean_liquidated_pnl"] is not None
        ]
        summary[policy] = {
            "closeout_dates": len(closeouts),
            "excluded_dates": len(daily) - len(closeouts),
            "mean_daily_liquidated_pnl": _mean_or_none(closeouts),
            "mean_daily_reward": fmean(row["mean_reward"] for row in rows),
            "mean_daily_abs_inventory": fmean(row["mean_abs_inventory"] for row in rows),
            "mean_daily_marked_max_drawdown": fmean(
                row["mean_marked_max_drawdown"] for row in rows
            ),
            "mean_daily_fill_events": fmean(row["mean_fill_events"] for row in rows),
        }
    comparisons = {}
    for baseline in policy_names:
        if baseline == "ppo":
            continue
        pairs = [
            (row["policies"]["ppo"], row["policies"][baseline])
            for row in daily
            if row["policies"]["ppo"]["mean_liquidated_pnl"] is not None
            and row["policies"][baseline]["mean_liquidated_pnl"] is not None
        ]
        differences = [a["mean_liquidated_pnl"] - b["mean_liquidated_pnl"] for a, b in pairs]
        comparisons[baseline] = {
            "paired_dates": len(pairs),
            "excluded_dates": len(daily) - len(pairs),
            "mean_daily_pnl_difference": _mean_or_none(differences),
            "positive_differences": sum(value > 0 for value in differences),
            "mean_daily_pnl_difference_by_seed": {
                seed: _mean_or_none(
                    [
                        a["liquidated_pnl_by_seed"][seed] - b["liquidated_pnl_by_seed"][seed]
                        for a, b in pairs
                    ]
                )
                for seed in map(str, seeds)
            },
        }
    return {
        "latency_ns": latency,
        "dates": daily,
        "policies": summary,
        "ppo_minus_baselines": comparisons,
    }


def run_walkforward(
    dataset: Dataset,
    *,
    output: Path,
    min_train_dates: int,
    seeds: tuple[int, ...],
    replay: Replay,
    training: Training,
    train_latency_ns: int,
    eval_latencies_ns: tuple[int, ...],
) -> dict:
    """Run independent PPO trainings per date and seed and publish the complete study."""
    if not 1 <= min_train_dates < len(dataset.sessions):
        raise ValueError("min_train_dates must leave at least one held-out date")
    if not seeds or len(set(seeds)) != len(seeds) or any(not 0 <= seed < 2**32 for seed in seeds):
        raise ValueError("provide distinct policy seeds in [0, 2^32)")
    if replay.tick_size != dataset.tick_size:
        raise ValueError("replay and dataset tick sizes must match")
    if output.exists():
        raise ValueError(f"output already exists: {output}; choose a fresh study directory")

    baseline = AvellanedaStoikovConfig()
    observations = {latency: {} for latency in eval_latencies_ns}
    folds = []
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=f".{output.name}-") as temp:
        staging = Path(temp) / "study"
        for index in range(min_train_dates, len(dataset.sessions)):
            test = dataset.sessions[index]
            training_sessions = [row.session for row in dataset.sessions[:index]]
            day = test.date.isoformat()
            runs = []
            for seed in seeds:
                run = Path("folds") / day / f"seed-{seed}"
                result = run_experiment(
                    training_sessions,
                    [test.session],
                    replay=replay,
                    config=replace(training, seed=seed),
                    train_latency_ns=train_latency_ns,
                    eval_latencies_ns=eval_latencies_ns,
                    output=staging / run,
                    avellaneda_stoikov=baseline,
                )
                for scenario in result["scenarios"]:
                    policies = observations[scenario["latency_ns"]].setdefault(day, {})
                    for name, policy in scenario["policies"].items():
                        policies.setdefault(name, {})[seed] = policy["sessions"][0]
                runs.append(
                    {
                        "seed": seed,
                        "actual_steps": result["training"]["actual_steps"],
                        "report": (run / "report.json").as_posix(),
                        "checkpoint_sha256": result["checkpoint"]["sha256"],
                    }
                )
            folds.append(
                {"test_date": day, "train_dates": [s.name for s in training_sessions], "runs": runs}
            )

        training_parameters = asdict(training)
        training_parameters.pop("seed")
        summary = {
            "schema_version": 1,
            "dataset": {
                "symbol": dataset.symbol,
                "manifest_sha256": dataset.manifest_sha256,
                "sessions": [
                    {"date": row.date.isoformat(), "source": row.source, **row.session.manifest()}
                    for row in dataset.sessions
                ],
            },
            "training": {"seeds": seeds, "latency_ns": train_latency_ns, **training_parameters},
            "avellaneda_stoikov": asdict(baseline),
            "replay": asdict(replay),
            "versions": result["versions"],
            "folds": folds,
            "scenarios": [
                _aggregate_latency(latency, days, seeds) for latency, days in observations.items()
            ],
        }
        (staging / "study.json").write_text(
            json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        staging.rename(output)
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--min-train-dates", type=int, default=2)
    parser.add_argument("--seeds", type=int, nargs="+", default=[17, 42, 101])
    parser.add_argument("--total-steps", type=int, default=8192)
    parser.add_argument("--rollout-steps", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--decision-events", type=int, default=20)
    parser.add_argument("--inventory-limit", type=int, default=10)
    parser.add_argument("--inventory-penalty", type=float, default=0.05)
    parser.add_argument("--maker-fee", type=float, default=0.0)
    parser.add_argument("--liquidation-fee", type=float, default=0.0)
    parser.add_argument("--start-ns", type=int)
    parser.add_argument("--end-ns", type=int)
    parser.add_argument("--train-latency-ns", type=int, default=100_000)
    parser.add_argument("--eval-latency-ns", type=int, nargs="+", default=[0, 100_000, 500_000])
    args = parser.parse_args(argv)
    try:
        dataset = load_manifest(args.manifest)
        replay = Replay(
            tick_size=dataset.tick_size,
            decision_events=args.decision_events,
            inventory_limit=args.inventory_limit,
            inventory_penalty=args.inventory_penalty,
            maker_fee=args.maker_fee,
            liquidation_fee=args.liquidation_fee,
            start_ns=args.start_ns,
            end_ns=args.end_ns,
        )
        training = Training(
            total_steps=args.total_steps,
            rollout_steps=args.rollout_steps,
            batch_size=args.batch_size,
            epochs=args.epochs,
        )
        report = run_walkforward(
            dataset,
            output=args.output,
            min_train_dates=args.min_train_dates,
            seeds=tuple(args.seeds),
            replay=replay,
            training=training,
            train_latency_ns=args.train_latency_ns,
            eval_latencies_ns=tuple(args.eval_latency_ns),
        )
    except (OSError, TypeError, ValueError) as error:
        parser.exit(2, f"walk-forward: {error}\n")
    print(
        f"Evaluated {len(report['folds'])} later dates. Report is at {args.output / 'study.json'}."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
