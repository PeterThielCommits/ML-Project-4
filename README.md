# Steppe MM

**Level 3 market-making research in C++20 and PyTorch**

Steppe MM replays exchange messages to reconstruct the displayed order book, then inserts a simulated market maker into the queue. It tests how quote latency, inventory risk, and partial executions affect performance against simple quoting rules. It includes an official Nasdaq ITCH path and a reproducible synthetic Kazakhstan FX case study anchored to the National Bank's USD/KZT reference rate.

| Layer | Implementation |
|---|---|
| Market data | Nasdaq TotalView-ITCH 5.0 binary files and classic Ethernet PCAP with MoldUDP64; normalized NumPy event tapes |
| Simulator | C++20 visible order reconstruction and FIFO shadow quotes; post-only checks, delayed cancellation, position bounds, fees, and terminal closeout through depth |
| Policy | Gymnasium and pybind11; Stable-Baselines3 PPO with a PyTorch MLP; separate passive offsets for bid and ask |
| Evaluation | Chronological or independently seeded sessions; no-quote, fixed-touch, and inventory-skew controls; paired latency sweeps |

## Results

The AAPL walk-forward study covers five historical sessions, with three test dates and three independent PPO training seeds for each date. PPO earned the highest mean closeout P&L among quoting policies, which was negative at all four tested latencies. Its performance varied with the seed and day. In the synthetic USD/KZT study, the volatility-aware baseline took smaller positions than inventory skew and earned the highest mean inventory-penalized reward at 2 ms. [AAPL study](docs/walk-forward.md#measured-results) · [Kazakhstan study](docs/kazakhstan.md#volatility-aware-follow-up)

## Run the project

Use Python 3.10 or newer and a C++20 compiler. On Linux, install the CPU build of PyTorch first if you only need CPU training.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu 'torch>=2.3,<3'
python -m pip install '.[rl,dev]'
python -m pytest -q
```

Train and evaluate PPO with a short synthetic run.

```bash
python -m steppe_mm.experiment --output artifacts/smoke \
  --train-sessions 2 --test-sessions 2 --events 600 \
  --total-steps 128 --rollout-steps 64 --batch-size 32
```

This writes a loadable `ppo.zip` checkpoint and a `report.json` with session fingerprints, per-policy P&L and risk metrics, and results at several quote latencies. For a data-only install, use `python -m pip install .`.

## Replay data and inspect the model

```bash
mkdir -p data
python -m steppe_mm.ingest raw/12302019.NASDAQ_ITCH50.gz data/2019-12-30-AAPL.npy \
  --symbol AAPL > data/2019-12-30-AAPL.ingest.json
```

- [Feed formats, sample sources and event contract](docs/feed-format.md)
- [Queue, latency, reward and accounting model](docs/simulator.md)
- [PPO protocol and historical experiment commands](docs/experiments.md)
- [Dated walk-forward study and volatility-aware baseline](docs/walk-forward.md)
- [Kazakhstan FX and nFactorial community case study](docs/kazakhstan.md)
- [Research plan](docs/research-plan.md)

The replay estimates fills against observed visible executions under a small-strategy assumption. It leaves the historical market path exogenous. Dataset scope, time windows, fees, and the matching rule matter when interpreting the results.

## Test and benchmark the native loop

```bash
cmake -S . -B build/native -DCMAKE_BUILD_TYPE=Release \
  -DSTEPPE_BUILD_PYTHON=OFF -DSTEPPE_BUILD_TESTS=ON -DSTEPPE_BUILD_BENCHMARK=ON
cmake --build build/native --parallel
ctest --test-dir build/native --output-on-failure
./build/native/steppe_benchmark 1000000 7
```

The benchmark measures native replay and periodic quote updates on a generated workload. File decoding, Python observation creation, and PPO updates run outside the timed section.
