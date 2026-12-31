# Level 3 market-making research plan

The objective is to measure how queue position and order latency affect a policy's ability to earn spread while controlling inventory. The project uses historical order-by-order replay and a deterministic synthetic fixture for reproducible experiments.

| Component | Acceptance evidence |
|---|---|
| Native replay | Reconstruct visible depth, replay partial cancellations and executions, preserve FIFO, and enforce quote latency, fees, and position bounds. Verify ordering and P&L with deterministic traces. |
| Data ingestion | Decode Nasdaq TotalView-ITCH 5.0 messages, including classic PCAP captures carrying MoldUDP64, and convert them to a documented event tape. Verify datagram continuity and fail explicitly on invalid input. |
| Trading environment | Expose the engine through pybind11 and a Gymnasium environment. Advance batches of events in C++, release the GIL, and surface policy observations and accounting after each decision. |
| Policy and evaluation | Train PyTorch PPO on separate episodes. Compare against fixed and inventory-skewed quotes on held-out sessions. Record P&L, inventory, fills, drawdown, and the effect of latency. |
| Kazakhstan case study | Use verified public Kazakhstan market sources for context. Record dataset provenance and distinguish synthetic experiments, daily price data, and executable Level 3 sessions. Cite the public nFactorial material used. |
| Delivery | Build from a clean checkout, run native and Python tests, time the native replay, and publish the reviewed branch through a PR. |

Replay precedes training. The simulator will insert a shadow order at displayed queue priority and use historical visible executions to infer fills. Historical events remain exogenous, so the model assumes the strategy is small enough to leave subsequent market behavior unchanged. The study will report raw performance measurements, and the simulated fills will carry that assumption.

The first implementation targets one symbol per tape, integer prices, and a CPU training path. The historical interface and synthetic path share the same simulator. Live connectivity and trading are outside the research scope.
