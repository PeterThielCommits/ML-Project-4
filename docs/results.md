# Experiment results

The experiments use a fixed PPO checkpoint at all evaluation latencies. The no-quote control had zero fills and zero P&L in every run. Terminal P&L accounts for clearing residual inventory through displayed depth. The quoted results are outcomes of the shadow-fill model.

## Synthetic USD/KZT case

Training used 32,768 PPO decisions on 12 seeded sessions. Evaluation used eight independent sessions of 16,000 events each and four latency settings. The starting midpoint is 53,024 tiyn, derived from the National Bank's dated USD/KZT rate. [Parameters and reproduction](kazakhstan.md) · [Full experiment report](evidence/synthetic-kzt.json) · [Reference-rate manifest](evidence/nbk-reference.json)

![Synthetic USD/KZT mean closeout P&L and inventory by quote latency](evidence/kzt-latency.png)

| Quote latency | Fixed touch P&L | Inventory skew P&L | PPO P&L |
|---:|---:|---:|---:|
| 0 µs | 518.63 | 388.35 | 92.40 |
| 100 µs | 505.50 | 380.78 | 93.36 |
| 500 µs | 431.84 | 329.11 | 100.30 |
| 2,000 µs | 251.44 | 189.99 | 130.64 |

P&L is in tiyn. Fixed touch had insufficient closeout depth in one session each at 0 and 100 µs. Those two means use seven valid closeouts. All other cells use eight.

At the training latency of 100 µs, PPO traded less often and carried a smaller average position than fixed touch. Inventory skew achieved a lower mean absolute position than PPO (0.76 versus 2.20 units), with a higher mean closeout P&L and lower mean marked drawdown (18.19 versus 58.16 tiyn). Across the synthetic latency sweep, inventory skew also earned the highest mean cumulative risk-penalized reward of the quoting policies.

## Historical Nasdaq AAPL smoke study

The experiment trains on 30 October 2019 and evaluates on 30 December 2019. Each tape retains orders from early trading through 09:32:30 Eastern. Decisions run from 09:30:15 through 09:32:30 after the opening cross. The training tape has 38,762 visible events, and the evaluation tape has 44,033. Both came from complete length-prefixed records in byte-range downloads of the official archives. The AAPL and system records were kept in source order. [October source](https://emi.nasdaq.com/ITCH/Nasdaq%20ITCH/10302019.NASDAQ_ITCH50.gz) · [December source](https://emi.nasdaq.com/ITCH/Nasdaq%20ITCH/12302019.NASDAQ_ITCH50.gz) · [Full experiment report](evidence/historical-aapl.json)

```bash
mkdir -p data
python -m steppe_mm.ingest raw/10302019.NASDAQ_ITCH50.gz data/2019-10-30-AAPL.npy \
  --symbol AAPL > data/2019-10-30-AAPL.ingest.json
python -m steppe_mm.ingest raw/12302019.NASDAQ_ITCH50.gz data/2019-12-30-AAPL.npy \
  --symbol AAPL > data/2019-12-30-AAPL.ingest.json
python -m steppe_mm.experiment --output artifacts/nasdaq-aapl \
  --train-tape data/2019-10-30-AAPL.npy --test-tape data/2019-12-30-AAPL.npy \
  --tick-size 100 --start-ns 34215000000000 --end-ns 34350000000000 \
  --seed 42 --total-steps 8192 --rollout-steps 512 --batch-size 64 \
  --maker-fee 0 --liquidation-fee 30 --train-latency-ns 100000 \
  --eval-latency-ns 0 100000 500000 2000000
```

Using the full archives preserves the decision window and changes the input event counts and full-array hashes. For the recorded extracts, the SHA-256 digests of the raw length-prefixed AAPL and system records are `1085a03a213e6c112e222321d7e89b15cdf75592fec2d114e46d148c7aaf3d5d` and `2351f9dfa5b4c2db103e78f993bbecfc447fa6db3bc3dc631c9e763beda45e45`, in chronological order. The report also includes normalized-array digests.

| Quote latency | Fixed touch P&L | Inventory skew P&L | PPO P&L |
|---:|---:|---:|---:|
| 0 µs | −$1.802 | −$1.990 | $1.411 |
| 100 µs | −$2.483 | −$2.390 | $1.018 |
| 500 µs | −$3.048 | −$2.153 | $1.752 |
| 2,000 µs | −$2.191 | −$1.663 | $2.780 |

In this single held-out opening window, PPO earned higher closeout P&L, while inventory skew generally incurred a smaller inventory penalty. At 100 µs, PPO filled eight times and inventory skew filled 60 times. The reported advantage is sensitive to the window, the small number of fills, and the counterfactual matching and fee assumptions. One training date and one evaluation date provide a smoke study of the pipeline. They cannot establish a general historical performance advantage.

## Follow-up studies

The AAPL walk-forward study adds three held-out windows and a fixed set of PPO seeds. The Kazakhstan follow-up compares the volatility-aware baseline on the original synthetic sessions. [AAPL walk-forward results](walk-forward.md#measured-results) · [Kazakhstan volatility baseline](kazakhstan.md#volatility-aware-follow-up)

## Native replay throughput

The C++ benchmark processed one million generated events per trial, including periodic quote updates every 256 events. On the cloud runner's AMD EPYC 7763 with GCC 14.2 and a Release build, seven trials measured a median of **19.8 million events/s** and a range of **18.4–21.9 million events/s**. The benchmark reported 179,692 shadow fill events in its last trial. Timing starts after tape construction and the warm-up book, and excludes feed parsing, Python observation conversion and policy inference. [Benchmark command](../README.md#test-and-benchmark-the-native-loop)
