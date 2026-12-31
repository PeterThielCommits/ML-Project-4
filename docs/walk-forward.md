# Walk-forward evaluation on historical order flow

The runner trains on strictly earlier sessions and evaluates on the next supplied date. Each fold starts a fresh PPO policy for every requested seed. Dates enter the training set only after they have been tested. Evaluation uses the same historical event windows, order sizes, fees, inventory limits and quote latencies for every policy.

## Reproduce the AAPL study

The [dataset manifest](studies/aapl-2019.json) identifies five public Nasdaq sessions and records a SHA-256 digest for each normalized tape. Tape paths are relative to the manifest. The runner checks the declared date order and verifies each digest. ITCH stores exchange time within the day, so the source provenance supplies the calendar date.

From the repository root, build the extracts. Each source requires a bounded gzip prefix that includes the first message after 09:32:30 Eastern. The converter replays the earlier history to preserve queue state and stops after the inclusive cutoff. The commands use up to approximately 384 MiB per archive.

```bash
set -e
mkdir -p data
for day in 2019-01-30 2019-07-30 2019-08-30 2019-10-30 2019-12-30; do
  IFS=- read -r year month dom <<< "$day"
  archive="${month}${dom}${year}.NASDAQ_ITCH50.gz"
  curl -fLS --range 0-402653183 --max-filesize 402653184 \
    "https://emi.nasdaq.com/ITCH/Nasdaq%20ITCH/$archive" -o "data/$archive.part"
  python -m steppe_mm.ingest "data/$archive.part" "data/$day-AAPL.npy" \
    --symbol AAPL --through-ns 34350000000000 > "data/$day-AAPL.ingest.json"
done
```

Train and evaluate the folds. Pick a fresh output directory for each study. Individual checkpoints and reports are retained under `folds/`, with `study.json` summarizing the complete run.

```bash
python -m steppe_mm.walkforward docs/studies/aapl-2019.json \
  --output artifacts/aapl-walk-forward --min-train-dates 2 \
  --seeds 17 42 101 --total-steps 8192 \
  --start-ns 34215000000000 --end-ns 34350000000000 \
  --liquidation-fee 30 --eval-latency-ns 0 100000 500000 2000000
```

The decision window begins at 09:30:15 Eastern and ends at 09:32:30. Each policy starts flat. The modeled maker fee is zero and the terminal closeout fee is 0.003 USD per share. The fees are illustrative research parameters.

## Volatility-aware baseline

The walk-forward runner includes an Avellaneda–Stoikov approximation alongside the original policies. The policy estimates variance in ticks squared from an exponentially weighted average of squared midpoint moves observed at decision boundaries. It starts at zero and resets between sessions. The reservation price shifts by `−inventory × γ × variance × horizon` ticks. The half-spread is `γ × variance × horizon / 2 + log(1 + γ/k) / γ` ticks. The fixed horizon is ten event-count decisions, risk aversion `γ` is 0.1, arrival decay `k` is 0.75 and the variance update weight is 0.1. The price targets are projected outward onto the same passive quote grid available to PPO. A target outside that grid disables the corresponding quote. The default arrival decay is an experiment parameter and is held fixed across all dates. [Avellaneda and Stoikov, 2008](https://doi.org/10.1080/14697680701381228)

Add `--avellaneda-stoikov` to a standalone `steppe_mm.experiment` command to include the same policy.

## Read the report

A calendar date is the unit of comparison. The summary first averages policies over the fixed seeds within a date, then averages across dates. Latency scenarios are reported separately. A P&L comparison excludes a date if either policy lacks a valid depth-based closeout for any seed. It uses that same matched set for each per-seed difference. The report keeps the excluded-date counts and raw per-date, per-seed P&L alongside marked drawdown and inventory.

The five archive dates are irregularly spaced. The study has three held-out opening windows and is an exploratory comparison under a displayed-flow fill model.

## Measured results

The study ingested **270,403** visible events across five AAPL tapes. Nine separate PPO trainings took **73,728** environment decisions in total. Every policy and seed had sufficient displayed depth for terminal closeout in the three held-out windows at all four latencies. The no-quote control had zero fills and zero P&L. [Full study report](evidence/aapl-walk-forward.json)

![AAPL closeout P&L by held-out date and quote latency](evidence/aapl-walk-forward.png)

| Quote latency | Fixed touch | Inventory skew | Avellaneda–Stoikov | PPO |
|---:|---:|---:|---:|---:|
| 0 µs | −$2.084 | −$1.346 | −$0.732 | −$0.157 |
| 100 µs | −$2.017 | −$1.327 | −$0.753 | −$0.172 |
| 500 µs | −$1.804 | −$1.336 | −$0.866 | −$0.302 |
| 2,000 µs | −$1.301 | −$1.523 | −$1.120 | −$0.074 |

Values are mean closeout P&L in USD per held-out window. At the 100 µs training latency, PPO earned an average **$0.581** more than Avellaneda–Stoikov and beat it on two of the three dates. The mean P&L across dates was positive for only one of the three PPO seeds, and the seed-averaged P&L was below the no-quote control at every latency. Avellaneda–Stoikov had a lower marked drawdown at 100 µs (**$1.02** versus **$3.33** for PPO), as well as a higher mean cumulative inventory-penalized reward. The single-window gain reported in the original AAPL smoke study therefore varies with the training seed and date selection. [Original historical smoke study](results.md#historical-nasdaq-aapl-smoke-study)
