# PPO evaluation protocol

The experiment tests whether a policy that observes depth, queue position, and inventory can improve liquidated P&L over simple quoting policies on unseen sessions. Each policy uses the same simulator, risk bounds, fee assumptions, and decision interval. Executions come from the replay's visible order flow.

## Reproduce an experiment

Run the following after installing the project with its training dependencies.

```bash
python -m steppe_mm.experiment --output artifacts/research \
  --seed 42 --train-sessions 8 --test-sessions 5 --events 12000 \
  --total-steps 16384 --rollout-steps 512 --batch-size 64 \
  --train-latency-ns 100000 --eval-latency-ns 0 100000 500000
```

Use `--initial-mid` to change the synthetic starting price and `--tick-size` to set the price grid. For a pipeline smoke test, use `--train-sessions 2 --test-sessions 2 --events 600 --total-steps 128 --rollout-steps 64 --batch-size 32`. The experiment writes `ppo.zip` and `report.json` to the output directory. The checkpoint can be loaded by Stable-Baselines3. Load only checkpoints from sources you trust.

For a historical experiment, supply complete single-symbol normalized sessions in chronological order, with every training date preceding the first test date. ITCH timestamps are nanoseconds since midnight. The tape itself carries no calendar date, so chronological ordering depends on the session provenance. The runner rejects overlap in normalized tape content across all inputs.

```bash
python -m steppe_mm.experiment --output artifacts/historical \
  --train-tape data/20241104.npy --train-tape data/20241105.npy \
  --test-tape data/20241106.npy --test-tape data/20241107.npy \
  --tick-size 100 --train-latency-ns 100000 --eval-latency-ns 0 100000 500000
```

Set `--tick-size` in input price units. For a USD 0.01 price increment with ITCH's 1/10,000-dollar unit, it is 100. Fees and P&L use input price units. Use `--start-ns` and `--end-ns` to restrict decisions to a continuous market window. The replay still applies the earlier events needed to reconstruct its opening book. At each decision the reward subtracts the configured inventory penalty in ticks multiplied by inventory squared.

For a dated manifest and expanding training windows, use the [walk-forward runner](walk-forward.md). Add `--avellaneda-stoikov` to include the volatility-aware comparator in a standalone run.

## Training and comparison

PPO uses the PyTorch MLP policy in Stable-Baselines3, with one CPU thread and a recorded seed. Each action chooses a separate passive offset for bid and ask or disables a side. The simulator applies the same feature transforms in training and evaluation. Synthetic train and test tapes come from distinct deterministic seeds derived from `--data-seed`. It defaults to the policy's `--seed`. Fix `--data-seed` when comparing multiple policy seeds on the same sessions. Historical experiments should fix the date split and hyperparameters before evaluation.

Each held-out session runs all four policies at every evaluation latency.

| Policy | Quote rule |
|---|---|
| No quotes | Disable both sides. This is the accounting control. |
| Fixed touch | Quote at the historical best bid and ask. |
| Inventory skew | Quote the inventory-reducing side at the touch and widen the inventory-increasing side as inventory grows. |
| PPO | Select the maximum-probability offset for each side. The checkpoint stays fixed across all evaluation latencies. |

`report.json` contains data fingerprints, seeds, hyperparameters, dependency versions, per-session results, and aggregate comparisons. Liquidated P&L includes the cost of clearing residual inventory through the displayed book. A closeout with insufficient depth is flagged and has `null` liquidated P&L. Comparisons use sessions where both policies have a valid closeout and report how many sessions were excluded. Marked P&L and drawdown use decision-time mid marks. Fill count, shares, fees, rejected quotes, and sampled inventory describe how the policy generated that P&L.

The report gives mean divided by sample standard deviation of decision-level mid-marked equity changes. This is a nonannualized descriptive statistic, with `null` when variance is undefined or zero. Decision boundaries are sampled by event count, so one decision need not span the same wall-clock interval as another. The report also gives the paired PPO-minus-baseline terminal P&L and a percentile bootstrap interval across held-out sessions when at least two sessions are available. Treat the interval as exploratory when the sessions are few or dependent.

The smoke test verifies that a short training run produces a loadable checkpoint, all policies replay the same session IDs, no quotes produce no trading P&L, and each report includes the requested latency scenarios. Evidence of outperformance requires held-out sessions representative of the target venue and a separate sensitivity analysis of replay assumptions.
