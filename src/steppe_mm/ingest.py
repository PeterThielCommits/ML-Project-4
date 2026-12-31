"""Convert historical Nasdaq ITCH files or PCAP captures to replay tapes."""

from __future__ import annotations

import argparse
import gzip
import json
import shutil
import struct
import zlib
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from ipaddress import IPv4Address
from pathlib import Path
from tempfile import TemporaryDirectory, TemporaryFile

import numpy as np

from .feeds import FeedFormatError
from .feeds.itch import NANOSECONDS_PER_DAY, ItchDecoder, framed_messages, message_timestamp
from .feeds.pcap import PCAP_MAGIC, PCAPNG_MAGIC, mold_messages

TAPE_ROW = struct.Struct("<7q")


@dataclass(frozen=True)
class IngestSummary:
    source: str
    source_format: str
    output: str
    symbol: str
    rows: int
    first_timestamp_ns: int | None
    last_timestamp_ns: int | None
    market_start_ns: int | None
    market_end_ns: int | None
    dst_ip: str | None
    dst_port: int | None
    price_currency: str = "USD"
    price_scale: int = 10_000
    through_ns: int | None = None
    stopped_at_cutoff: bool = False


def convert(
    source: Path,
    output: Path,
    *,
    symbol: str,
    source_format: str | None = None,
    dst_ip: str | None = None,
    dst_port: int | None = None,
    through_ns: int | None = None,
) -> IngestSummary:
    """Validate and publish a single-symbol, sequential NumPy tape."""
    source, output = Path(source), Path(output)
    if source.resolve() == output.resolve():
        raise FeedFormatError("input and output must be different files")
    symbol = symbol.strip().upper()
    if not symbol or len(symbol) > 8 or any(not 33 <= ord(char) <= 126 for char in symbol):
        raise FeedFormatError("symbol must be 1–8 visible ASCII characters")
    if source_format not in (None, "itch", "pcap"):
        raise FeedFormatError("format must be itch or pcap")
    ip_bytes = None if dst_ip is None else IPv4Address(dst_ip).packed
    if dst_port is not None and not 1 <= dst_port <= 65535:
        raise FeedFormatError("destination port must be between 1 and 65535")
    if through_ns is not None and (
        type(through_ns) is not int or not 0 <= through_ns < NANOSECONDS_PER_DAY
    ):
        raise FeedFormatError("through_ns must be an integer timestamp within the trading day")

    decoder = ItchDecoder(symbol)
    rows = 0
    stopped_at_cutoff = False
    with TemporaryFile(dir=output.parent) as tape:
        try:
            with source.open("rb") as raw:
                compressed = raw.peek(2).startswith(b"\x1f\x8b")
                context = gzip.GzipFile(fileobj=raw) if compressed else nullcontext(raw)
                with context as stream:
                    if source_format is None:
                        magic = stream.peek(4)[:4]
                        source_format = (
                            "pcap" if magic in PCAP_MAGIC or magic == PCAPNG_MAGIC else "itch"
                        )
                    if source_format == "itch":
                        if ip_bytes is not None or dst_port is not None:
                            raise FeedFormatError("destination filters require a PCAP input")
                        messages = framed_messages(stream)
                    else:
                        if through_ns is not None:
                            raise FeedFormatError(
                                "through_ns requires a timestamp-ordered ITCH archive"
                            )
                        messages = mold_messages(stream, dst_ip=ip_bytes, dst_port=dst_port)

                    for index, message in enumerate(messages, start=1):
                        try:
                            if through_ns is not None and message_timestamp(message) > through_ns:
                                stopped_at_cutoff = True
                                break
                            row = decoder.consume(message)
                        except FeedFormatError as exc:
                            raise FeedFormatError(f"ITCH message {index}: {exc}") from exc
                        if row is not None:
                            tape.write(TAPE_ROW.pack(*row))
                            rows += 1
        except (gzip.BadGzipFile, EOFError, zlib.error) as exc:
            raise FeedFormatError(f"invalid gzip input: {exc}") from exc

        if not rows:
            raise FeedFormatError(f"no visible order events for {symbol}")

        tape.seek(0)
        with TemporaryDirectory(dir=output.parent) as staging:
            temporary = Path(staging) / "tape.npy"
            with temporary.open("wb") as handle:
                np.lib.format.write_array_header_1_0(
                    handle, {"descr": "<i8", "fortran_order": False, "shape": (rows, 7)}
                )
                shutil.copyfileobj(tape, handle, length=1024 * 1024)
            temporary.replace(output)

    return IngestSummary(
        source=str(source),
        source_format=source_format,
        output=str(output),
        symbol=symbol,
        rows=rows,
        first_timestamp_ns=decoder.first_timestamp,
        last_timestamp_ns=decoder.last_timestamp,
        market_start_ns=decoder.market_start,
        market_end_ns=decoder.market_end,
        dst_ip=dst_ip,
        dst_port=dst_port,
        through_ns=through_ns,
        stopped_at_cutoff=stopped_at_cutoff,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "input", type=Path, help="length-prefixed ITCH or classic PCAP (gzip accepted)"
    )
    parser.add_argument("output", type=Path, help="destination NumPy tape")
    parser.add_argument("--symbol", required=True, help="Nasdaq stock symbol")
    parser.add_argument("--format", choices=("itch", "pcap"), help="override format detection")
    parser.add_argument("--dst-ip", help="IPv4 destination filter for a PCAP")
    parser.add_argument("--dst-port", type=int, help="UDP destination port filter for a PCAP")
    parser.add_argument(
        "--through-ns",
        type=int,
        help="stop a timestamp-ordered ITCH archive at the inclusive exchange timestamp",
    )
    options = parser.parse_args(argv)
    try:
        summary = convert(
            options.input,
            options.output,
            symbol=options.symbol,
            source_format=options.format,
            dst_ip=options.dst_ip,
            dst_port=options.dst_port,
            through_ns=options.through_ns,
        )
    except (OSError, ValueError) as exc:
        parser.exit(2, f"ingest: {exc}\n")
    print(json.dumps(asdict(summary), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
