"""Train a CPU PPO policy and compare it with baselines on held-out L3 tapes."""

import argparse
import hashlib
import json
import platform
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from importlib import metadata
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from .metrics import EpisodeAccounting, EpisodeResult, paired_difference, summarize
from .policies import DISABLED_OFFSET, AvellanedaStoikov, AvellanedaStoikovConfig

if TYPE_CHECKING:
    from stable_baselines3 import PPO

    from .env import MarketMakingEnv

Tape = NDArray[np.int64]
Action = Callable[[NDArray[np.float32], dict], NDArray[np.int64]]


@dataclass(frozen=True)
class Session:
    tape: Tape
    name: str
    digest: str
    synthetic_seed: int | None = None
    synthetic_initial_mid: int | None = None

    def manifest(self) -> dict[str, str | int | None]:
        return {
            "session": self.name,
            "event_count": len(self.tape),
            "sha256_normalized_events": self.digest,
            "synthetic_seed": self.synthetic_seed,
            "synthetic_initial_mid": self.synthetic_initial_mid,
        }


@dataclass(frozen=True)
class Training:
    seed: int = 42
    total_steps: int = 16_384
    rollout_steps: int = 512
    batch_size: int = 64
    learning_rate: float = 3e-4
    epochs: int = 5
    gamma: float = 0.99
    gae_lambda: float = 0.95
    entropy_coefficient: float = 0.01
    clip_range: float = 0.2

    def __post_init__(self) -> None:
        if not 0 <= self.seed < 2**32:
            raise ValueError("seed must be in [0, 2^32)")
        if self.total_steps <= 0:
            raise ValueError("total steps must be positive")
        if self.batch_size < 2 or self.rollout_steps % self.batch_size:
            raise ValueError("batch size must be >= 2 and divide rollout steps")
        if self.rollout_steps < self.batch_size:
            raise ValueError("rollout steps must be at least the batch size")
        if self.epochs < 1 or not np.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("epochs and learning rate must be positive")


@dataclass(frozen=True)
class Replay:
    decision_events: int = 20
    quote_size: int = 1
    inventory_limit: int = 10
    maker_fee: float = 0.0
    liquidation_fee: float = 0.0
    inventory_penalty: float = 0.05
    tick_size: int = 1
    start_ns: int | None = None
    end_ns: int | None = None

    def make_env(self, sessions: list[Session], latency_ns: int) -> "MarketMakingEnv":
        from .env import MarketMakingEnv

        return MarketMakingEnv(
            [session.tape for session in sessions],
            latency_ns=latency_ns,
            **asdict(self),
        )


def _session(
    tape: Tape,
    name: str,
    synthetic_seed: int | None = None,
    synthetic_initial_mid: int | None = None,
) -> Session:
    if tape.ndim != 2 or tape.shape[1] != 7 or tape.dtype != np.int64 or not len(tape):
        raise ValueError(f"{name}: expected a nonempty int64 event tape with seven columns")
    # Use canonical little-endian values so equivalent arrays hash identically despite storage.
    contents = np.ascontiguousarray(tape, dtype="<i8")
    digest = hashlib.sha256(memoryview(contents).cast("B")).hexdigest()
    return Session(np.ascontiguousarray(tape), name, digest, synthetic_seed, synthetic_initial_mid)


def load_tape(path: Path, name: str) -> Session:
    """Load one historical tape and fingerprint its canonical event rows."""
    tape = np.load(path, mmap_mode="r", allow_pickle=False)
    if not isinstance(tape, np.ndarray):
        tape.close()
        raise TypeError(f"{path.name}: expected a single .npy array")
    return _session(tape, name)


def load_sessions(
    train_paths: Sequence[Path],
    test_paths: Sequence[Path],
    *,
    seed: int,
    train_count: int,
    test_count: int,
    events: int,
    tick_size: int,
    initial_mid: int = 10_000,
) -> tuple[list[Session], list[Session]]:
    if train_paths or test_paths:
        if not train_paths or not test_paths:
            raise ValueError("historical mode requires both train and test tapes")

        train = [load_tape(path, f"{i}:{path.name}") for i, path in enumerate(train_paths)]
        test = [load_tape(path, f"{i}:{path.name}") for i, path in enumerate(test_paths)]
    else:
        from .synthetic import make_tape

        if not (1 <= train_count < 2**31 and 1 <= test_count < 2**31):
            raise ValueError("synthetic train and test session counts must be in [1, 2^31)")

        def generate(split: str, count: int, offset: int) -> list[Session]:
            sessions = []
            for index in range(count):
                session_seed = (seed + offset + index) % 2**32
                tape = make_tape(
                    session_seed, events=events, initial_mid=initial_mid, tick_size=tick_size
                )
                sessions.append(_session(tape, f"{split}-{index:04d}", session_seed, initial_mid))
            return sessions

        train = generate("train", train_count, 0)
        test = generate("test", test_count, 2**31)
    seen: set[str] = set()
    for session in train + test:
        if session.digest in seen:
            raise ValueError(f"duplicate normalized tape content at {session.name}")
        seen.add(session.digest)
    return train, test


def _no_quotes(_observation: NDArray[np.float32], _info: dict) -> Tape:
    return np.array([DISABLED_OFFSET, DISABLED_OFFSET], dtype=np.int64)


def _fixed_touch(_observation: NDArray[np.float32], _info: dict) -> Tape:
    return np.zeros(2, dtype=np.int64)


def _inventory_skew(inventory_limit: int) -> Action:
    def choose(_observation: NDArray[np.float32], info: dict) -> Tape:
        inventory = int(info["inventory"])
        magnitude = abs(inventory)
        offset = (
            DISABLED_OFFSET
            if magnitude >= inventory_limit
            else (magnitude * 4 + inventory_limit - 1) // inventory_limit
        )
        bid = offset if inventory > 0 else 0
        ask = offset if inventory < 0 else 0
        return np.array([bid, ask], dtype=np.int64)

    return choose


def evaluate_episode(
    env: "MarketMakingEnv", action: Action, tape_index: int, seed: int
) -> EpisodeResult:
    observation, info = env.reset(seed=seed, options={"tape_index": tape_index})
    accounting = EpisodeAccounting(float(info["equity"]))
    terminated = truncated = False
    while not (terminated or truncated):
        observation, reward, terminated, truncated, info = env.step(action(observation, info))
        accounting.record(float(info["equity"]), int(info["inventory"]), float(reward))
    return accounting.result(
        liquidated_equity=info["liquidated_equity"],
        final_inventory=int(info["inventory"]),
        fill_events=int(info["fills"]),
        traded_shares=int(info["volume"]),
        fees=float(info["fees"]),
        rejected_quotes=int(info["rejected"]),
    )


def _train(sessions: list[Session], replay: Replay, config: Training, latency_ns: int) -> "PPO":
    from stable_baselines3 import PPO

    env = replay.make_env(sessions, latency_ns)
    try:
        model = PPO(
            "MlpPolicy",
            env,
            device="cpu",
            seed=config.seed,
            n_steps=config.rollout_steps,
            batch_size=config.batch_size,
            n_epochs=config.epochs,
            learning_rate=config.learning_rate,
            gamma=config.gamma,
            gae_lambda=config.gae_lambda,
            ent_coef=config.entropy_coefficient,
            clip_range=config.clip_range,
            policy_kwargs={"net_arch": {"pi": [64, 64], "vf": [64, 64]}},
        )
        model.learn(total_timesteps=config.total_steps)
        return model
    finally:
        env.close()


def _evaluate(
    model: "PPO",
    sessions: list[Session],
    replay: Replay,
    latency_ns: int,
    seed: int,
    avellaneda_stoikov: AvellanedaStoikovConfig | None,
) -> dict:
    def ppo_action(observation: NDArray[np.float32], _info: dict) -> Tape:
        return np.asarray(model.predict(observation, deterministic=True)[0], dtype=np.int64)

    policies = {
        "no_quotes": _no_quotes,
        "fixed_touch": _fixed_touch,
        "inventory_skew": _inventory_skew(replay.inventory_limit),
        "ppo": ppo_action,
    }
    env = replay.make_env(sessions, latency_ns)
    try:
        episodes = {
            name: [evaluate_episode(env, action, index, seed) for index in range(len(sessions))]
            for name, action in policies.items()
        }
        if avellaneda_stoikov is not None:
            episodes["avellaneda_stoikov"] = [
                evaluate_episode(
                    env,
                    AvellanedaStoikov(avellaneda_stoikov, replay.tick_size, replay.inventory_limit),
                    index,
                    seed,
                )
                for index in range(len(sessions))
            ]
    finally:
        env.close()
    return {
        "latency_ns": latency_ns,
        "policies": {
            name: {
                "summary": summarize(results),
                "sessions": [
                    {"session": session.name, **result}
                    for session, result in zip(sessions, results, strict=True)
                ],
            }
            for name, results in episodes.items()
        },
        "ppo_minus_baselines": {
            name: paired_difference(episodes["ppo"], results, seed)
            for name, results in episodes.items()
            if name != "ppo"
        },
    }


def run_experiment(
    train: list[Session],
    test: list[Session],
    *,
    replay: Replay,
    config: Training,
    train_latency_ns: int,
    eval_latencies_ns: Sequence[int],
    output: Path,
    avellaneda_stoikov: AvellanedaStoikovConfig | None = None,
) -> dict:
    try:
        import stable_baselines3
        import torch
    except ModuleNotFoundError as error:
        if error.name not in {"torch", "stable_baselines3"}:
            raise
        raise ValueError("install the training extra with pip install '.[rl]'") from error

    if not train or not test:
        raise ValueError("training and evaluation each need at least one session")
    if not eval_latencies_ns or min(train_latency_ns, *eval_latencies_ns) < 0:
        raise ValueError("latencies must be nonnegative and include an evaluation scenario")
    if len(set(eval_latencies_ns)) != len(eval_latencies_ns):
        raise ValueError("evaluation latencies must be unique")
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        model = _train(train, replay, config, train_latency_ns)
        scenarios = [
            _evaluate(model, test, replay, latency, config.seed, avellaneda_stoikov)
            for latency in eval_latencies_ns
        ]
        report = {
            "schema_version": 1,
            "data_source": "historical" if train[0].synthetic_seed is None else "synthetic",
            "training": {
                **asdict(config),
                "actual_steps": model.num_timesteps,
                "latency_ns": train_latency_ns,
                "device": "cpu",
                "cpu_threads": 1,
            },
            "replay": asdict(replay),
            "data": {
                "train": [session.manifest() for session in train],
                "test": [session.manifest() for session in test],
            },
            "versions": {
                "python": platform.python_version(),
                "stable-baselines3": stable_baselines3.__version__,
                **{
                    package: metadata.version(package)
                    for package in ("numpy", "gymnasium", "torch")
                },
            },
            "scenarios": scenarios,
        }
        if avellaneda_stoikov is not None:
            report["avellaneda_stoikov"] = asdict(avellaneda_stoikov)
        output.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=output, prefix=".experiment-") as temp:
            checkpoint = Path(temp) / "ppo.zip"
            report_path = Path(temp) / "report.json"
            model.save(checkpoint)
            checkpoint_hash = hashlib.sha256()
            with checkpoint.open("rb") as checkpoint_stream:
                for chunk in iter(lambda: checkpoint_stream.read(1024 * 1024), b""):
                    checkpoint_hash.update(chunk)
            report["checkpoint"] = {"file": checkpoint.name, "sha256": checkpoint_hash.hexdigest()}
            report_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", "utf-8")
            checkpoint.replace(output / checkpoint.name)
            report_path.replace(output / report_path.name)
        return report
    finally:
        torch.set_num_threads(previous_threads)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("artifacts/research"))
    parser.add_argument("--train-tape", type=Path, action="append", default=[])
    parser.add_argument("--test-tape", type=Path, action="append", default=[])
    parser.add_argument("--seed", type=int, default=42, help="policy seed")
    parser.add_argument(
        "--avellaneda-stoikov", action="store_true", help="include volatility-aware baseline"
    )
    parser.add_argument("--data-seed", type=int, help="synthetic seed, defaults to --seed")
    parser.add_argument("--train-sessions", type=int, default=8, help="synthetic mode")
    parser.add_argument("--test-sessions", type=int, default=5, help="synthetic mode")
    parser.add_argument("--events", type=int, default=12_000, help="synthetic events per session")
    parser.add_argument("--initial-mid", type=int, default=10_000, help="synthetic starting mid")
    parser.add_argument("--total-steps", type=int, default=16_384)
    parser.add_argument("--rollout-steps", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--decision-events", type=int, default=20)
    parser.add_argument("--quote-size", type=int, default=1)
    parser.add_argument("--inventory-limit", type=int, default=10)
    parser.add_argument("--inventory-penalty", type=float, default=0.05)
    parser.add_argument("--maker-fee", type=float, default=0.0)
    parser.add_argument("--liquidation-fee", type=float, default=0.0)
    parser.add_argument("--tick-size", type=int, default=1)
    parser.add_argument("--start-ns", type=int, help="start of decision window in tape time")
    parser.add_argument("--end-ns", type=int, help="end of decision window in tape time")
    parser.add_argument("--train-latency-ns", type=int, default=100_000)
    parser.add_argument(
        "--eval-latency-ns",
        type=int,
        nargs="+",
        default=[0, 100_000, 500_000],
        metavar="N",
    )
    args = parser.parse_args(argv)
    try:
        config = Training(
            seed=args.seed,
            total_steps=args.total_steps,
            rollout_steps=args.rollout_steps,
            batch_size=args.batch_size,
            epochs=args.epochs,
            learning_rate=args.learning_rate,
        )
        replay = Replay(
            decision_events=args.decision_events,
            quote_size=args.quote_size,
            inventory_limit=args.inventory_limit,
            maker_fee=args.maker_fee,
            liquidation_fee=args.liquidation_fee,
            inventory_penalty=args.inventory_penalty,
            tick_size=args.tick_size,
            start_ns=args.start_ns,
            end_ns=args.end_ns,
        )
        data_seed = config.seed if args.data_seed is None else args.data_seed
        if not 0 <= data_seed < 2**32:
            raise ValueError("data seed must be in [0, 2^32)")
        train, test = load_sessions(
            args.train_tape,
            args.test_tape,
            seed=data_seed,
            train_count=args.train_sessions,
            test_count=args.test_sessions,
            events=args.events,
            tick_size=replay.tick_size,
            initial_mid=args.initial_mid,
        )
        report = run_experiment(
            train,
            test,
            replay=replay,
            config=config,
            train_latency_ns=args.train_latency_ns,
            eval_latencies_ns=args.eval_latency_ns,
            output=args.output,
            avellaneda_stoikov=AvellanedaStoikovConfig() if args.avellaneda_stoikov else None,
        )
    except (OSError, TypeError, ValueError) as error:
        parser.error(str(error))
    print(
        f"Saved PPO at {args.output / 'ppo.zip'} and evaluated "
        f"{len(report['data']['test'])} held-out sessions. "
        f"Report is at {args.output / 'report.json'}."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
