# Replay and accounting model

```mermaid
flowchart LR
    A[Binary ITCH or PCAP] --> C[Normalized event tape]
    B[Seeded synthetic session] --> C
    C --> D[C++ visible book and shadow FIFO]
    D <-->|Batched replay and quote requests| E[Gymnasium via pybind11]
    E <-->|Observation, offsets, reward| F[PyTorch PPO or baseline]
    E --> G[Paired evaluation across quote latencies]
```

## Displayed book and queue

The engine indexes live orders by exchange order ID and stores total displayed size at each bid and ask level. The two ordered maps provide the best bid, best ask, and the levels required for closeout. An order's event index records its position in the arrival sequence. Partial execution and cancellation subtract size in place. Replacement removes the original order and gives the new reference a new arrival priority.

An accepted shadow quote starts behind the displayed quantity at its price. Removing an order that was already ahead reduces this quantity, including on a partial cancel. Actions that leave an active quote at the same price preserve its remaining size and its priority. A reduction alone cannot fill a quote. To infer a fill, the replay requires an execution at the recorded touch, with a shadow order already at the front of its own level and ahead of the historical execution by price or time. The fill uses the shadow limit price and is capped by the observed executed quantity, shadow size, and position capacity.

Order flow remains exogenous. An inferred fill is booked in the strategy ledger while the original execution is still applied to the historical book. The same observed liquidity can therefore appear in the historical path and the hypothetical strategy ledger. The model cannot estimate the effect of displaying the new quote on future order flow, hidden liquidity, auction allocation, or a hypothetical aggressor's full size. The replay uses Nasdaq-format historical input and a displayed price-time shadow approximation.

## Decision timing

A policy observes the post-event state, then submits separate desired bid and ask prices. Each side has five offsets behind the recorded touch, from zero through four ticks, and a disabled state. Requests arrive after the configured number of nanoseconds. The old quote can still fill while a cancel or replacement is in transit. Historical events stamped at the same time as an arrival take precedence. A new quote marketable against the recorded opposing touch is rejected. When the policy sees a missing or crossed touch, it requests cancellation of both sides.

The C++ engine advances through batches of events and releases Python's GIL during replay. A batch boundary is defined by the number of events, so wall-clock decision intervals vary with activity. Historical runs can set an explicit timestamp window. The earlier events are replayed with no strategy trades to establish the opening state. If the last warm-up event predates the window boundary, the first quote uses the window boundary as its submission time.

The policy receives normalized inventory, spread, displayed touch imbalance, last decision-mid movement, per-side queue ahead, per-side offset from the current touch, and active-quote and two-sided-book indicators. A missing or crossed book carries the last valid mid for interim accounting.

## Reward and P&L

Let inventory be (q), the cash ledger (C), and valid midpoint (m). Mid-marked equity is (C + qm). A signed fill of (v) units at price (p) changes cash by (-vp - f|v|), where (f) is the maker fee in input price units per traded unit. A positive fee costs cash and a negative fee is a rebate.

The reward is the change in equity divided by the quote tick, minus (lambda q^2) per decision. The last reward uses liquidated equity when available. Terminal closeout sweeps recorded bids for positive inventory or recorded asks for negative inventory, deducting a configurable fee. If displayed depth is insufficient, terminal liquidated P&L is recorded as unavailable and the reward falls back to the mid mark. This makes slippage visible without assigning liquidity past the last recorded level.
