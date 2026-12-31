# Historical feed ingestion

Convert one Nasdaq symbol and trading day into a NumPy tape. Nasdaq's public archive includes several historical ITCH 5.0 sessions. A full session can be several gigabytes, so store the original feed, conversion manifest, and tape outside version control. [Nasdaq historical samples](https://emi.nasdaq.com/ITCH/Nasdaq%20ITCH/)

```bash
python -m steppe_mm.ingest raw/01302019.NASDAQ_ITCH50.gz data/2019-01-30-AAPL.npy \
  --symbol AAPL > data/2019-01-30-AAPL.ingest.json

python -m steppe_mm.ingest raw/session.pcap data/capture-AAPL.npy \
  --symbol AAPL --dst-ip 233.252.0.1 --dst-port 12345 > data/capture-AAPL.ingest.json
```

Create the output directory before conversion and substitute the capture's destination address and port. The converter detects classic PCAP by its magic bytes and reads gzip by magic bytes regardless of extension. `--format itch` or `--format pcap` selects a parser explicitly. JSON on stdout records the source path, symbol, row count, market-hours markers when present, capture filters, and currency scale.

For timestamp-ordered raw archives, `--through-ns` stops after the inclusive exchange timestamp. It is useful with a bounded HTTP gzip prefix. Supply enough compressed data for the first frame beyond the boundary. The JSON field `stopped_at_cutoff` indicates whether that frame was observed. Bytes after the boundary are outside the validation window. See the [walk-forward data recipe](walk-forward.md).

Raw files use a two-byte big-endian record length followed by one ITCH message. The PCAP reader accepts classic Ethernet captures, including VLAN tags, containing unfragmented IPv4 UDP. It uses the MoldUDP64 session header, first message sequence number and block count, checking continuity across messages, heartbeats, and end-of-session packets. A sequence gap, duplicate, reordering, mixed flow, or mixed session fails conversion. Select one ordered downstream flow from the start of the session. If a capture begins later, sequence continuity only covers the observed interval, and missing earlier visible orders can make the book incomplete. [Classic PCAP format](https://www.ietf.org/archive/id/draft-ietf-opsawg-pcap-07.html) · [Nasdaq MoldUDP64 specification](https://www.nasdaqtrader.com/content/technicalsupport/specifications/dataproducts/moldudp64.pdf)

## Tape contract

The tape is a C-contiguous little-endian `int64` array with shape `(N, 7)` and rows in source message order. Load it with `np.load(path, mmap_mode="r", allow_pickle=False)`. Row fields follow this order.

| Index | Field | Meaning |
|---:|---|---|
| 0 | `timestamp_ns` | Nanoseconds since midnight in the source session. Ties retain message order. |
| 1 | `kind` | `0` add, `1` reduce displayed size, `2` delete, `3` execute, `4` replace. |
| 2 | `side` | `+1` bid or `-1` ask on an add. Other events use `0` and inherit side from the resting order. |
| 3 | `price` | Positive integer resting price on add or replace. Other events use `0`. ITCH units are USD × 10,000. |
| 4 | `qty` | Share count added, reduced, executed, or assigned to a replacement. Delete uses `0`. |
| 5 | `order_id` | Positive reference for the new or existing order. |
| 6 | `replacement_id` | Positive new reference on replace and `0` on other events. |

A one-cent quoting increment comprises 100 ITCH price units. Set the strategy's tick increment for the instrument and date under study. Replacements fully remove the old order and add the replacement with its new displayed quantity.

Nasdaq stock locates are session-specific. The decoder takes the target locate from a Stock Directory message or from a matching add when preparing an extract. It rejects conflicting symbol or locate assignments, malformed records, unknown messages, invalid quantities and missing order references in the selected book. Temporary rows are spooled to disk, and the completed NumPy tape is renamed into place after validation. Peak staging disk space is approximately twice the normalized payload. Decoder memory scales with the selected book's live orders and the directory of symbols.

## Execution interpretation

ITCH `A/F` add displayed orders, `X/D` reduce or delete them, `E` executes displayed quantity, and `U` replaces the order. A printable `C` reduces visible quantity as an execution. Tape evaluation uses the historical order's displayed price for queue inference, so the execution-price override is omitted. A non-printable `C` reduces the visible book without generating a shadow-fill opportunity because such executions can contribute to a later bulk cross print. Trades of hidden orders (`P`), cross trade prints (`Q`), and broken trade notices (`B`) have no direct effect on the displayed book. The tape omits administrative events such as halts and keeps only the regular market start and end times in the JSON metadata. [Nasdaq TotalView-ITCH 5.0, sections 1.1–1.5](https://www.nasdaqtrader.com/content/technicalsupport/specifications/dataproducts/NQTVITCHSpecification.pdf)

For continuous-session experiments, choose decision windows after opening-cross activity and before closing-cross activity, and audit halts using the original feed. Replay earlier book events as warm-up so queue positions reflect the book at the start of the decision window. The simple printable flag cannot identify every auction event or reconstruct allocation rules.

## Validation

Tests use compact constructed ITCH and MoldUDP64 records to verify both input paths and failure behavior. A separate format smoke test used bytes `0–8,388,607` of Nasdaq's public January 30, 2019 gzip, decompressed the prefix and retained its 721,022 complete messages. The decoder produced 457 AAPL order-book events between approximately 04:00 and 04:19 exchange time. This check covers historical premarket parsing. [Source gzip](https://emi.nasdaq.com/ITCH/Nasdaq%20ITCH/01302019.NASDAQ_ITCH50.gz)
