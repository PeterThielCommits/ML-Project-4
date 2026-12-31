from __future__ import annotations

import gzip
import json
import struct
import subprocess
import sys

import numpy as np
import pytest

from steppe_mm.ingest import FeedFormatError, convert


def header(kind: bytes, locate: int, timestamp: int) -> bytes:
    return struct.pack(">cHH", kind, locate, 0) + timestamp.to_bytes(6, "big")


def directory(locate: int, symbol: bytes) -> bytes:
    return header(b"R", locate, 1) + symbol.ljust(8) + bytes(20)


def add(
    locate: int,
    ts: int,
    order: int,
    side: bytes = b"B",
    symbol: bytes = b"TEST",
    kind: bytes = b"A",
) -> bytes:
    message = header(kind, locate, ts) + struct.pack(
        ">QcI8sI", order, side, 20, symbol.ljust(8), 1_234_500
    )
    return message + (b"MPID" if kind == b"F" else b"")


def framed(*messages: bytes) -> bytes:
    return b"".join(struct.pack(">H", len(message)) + message for message in messages)


def mold(sequence: int, *messages: bytes, count: int | None = None) -> bytes:
    return struct.pack(
        ">10sQH", b"20240101 A", sequence, len(messages) if count is None else count
    ) + framed(*messages)


def packet(payload: bytes, port: int = 12345, vlan: bool = False) -> bytes:
    ethernet = bytes(12) + (b"\x81\x00\x00\x01" if vlan else b"") + b"\x08\x00"
    ip = struct.pack(
        ">BBHHHBBH4s4s",
        0x45,
        0,
        28 + len(payload),
        0,
        0,
        32,
        17,
        0,
        bytes([192, 0, 2, 1]),
        bytes([233, 252, 0, 1]),
    )
    udp = struct.pack(">HHHH", 2000, port, 8 + len(payload), 0)
    return ethernet + ip + udp + payload


def pcap(*packets: bytes, endian: str = "<", nanoseconds: bool = False) -> bytes:
    magic = 0xA1B23C4D if nanoseconds else 0xA1B2C3D4
    return struct.pack(endian + "IHHIIII", magic, 2, 4, 0, 0, 65535, 1) + b"".join(
        struct.pack(endian + "IIII", 1, 0, len(frame), len(frame)) + frame for frame in packets
    )


def test_conversion_preserves_order_lifecycle_and_market_bounds(tmp_path):
    source = tmp_path / "itch.bin.gz"
    output = tmp_path / "session.npy"
    source.write_bytes(
        gzip.compress(
            framed(
                header(b"S", 0, 0) + b"O",
                directory(2, b"OTHER"),
                directory(3, b"TEST"),
                add(2, 2, 99, symbol=b"OTHER"),
                add(3, 3, 1),
                add(3, 4, 2, side=b"S", kind=b"F"),
                header(b"S", 0, 5) + b"Q",
                header(b"X", 3, 6) + struct.pack(">QI", 1, 2),
                header(b"E", 3, 7) + struct.pack(">QIQ", 1, 3, 101),
                header(b"C", 3, 7) + struct.pack(">QIQcI", 1, 4, 102, b"Y", 1_235_000),
                header(b"C", 3, 8) + struct.pack(">QIQcI", 1, 5, 103, b"N", 1_235_000),
                header(b"U", 3, 9) + struct.pack(">QQII", 1, 3, 10, 1_234_600),
                header(b"D", 3, 10) + struct.pack(">Q", 3),
                header(b"S", 0, 11) + b"M",
            )
        )
    )

    summary = convert(source, output, symbol="test")

    expected = [
        [3, 0, 1, 1_234_500, 20, 1, 0],
        [4, 0, -1, 1_234_500, 20, 2, 0],
        [6, 1, 0, 0, 2, 1, 0],
        [7, 3, 0, 0, 3, 1, 0],
        [7, 3, 0, 0, 4, 1, 0],
        [8, 1, 0, 0, 5, 1, 0],
        [9, 4, 0, 1_234_600, 10, 1, 3],
        [10, 2, 0, 0, 0, 3, 0],
    ]
    tape = np.load(output, mmap_mode="r", allow_pickle=False)
    np.testing.assert_array_equal(tape, expected)
    assert tape.dtype == np.int64
    assert summary.rows == len(expected)
    assert summary.market_start_ns == 5
    assert summary.market_end_ns == 11
    assert summary.symbol == "TEST"


@pytest.mark.parametrize(("endian", "nanoseconds"), [("<", False), (">", True)])
def test_pcap_mold_filters_decodes_and_validates_control_packets(tmp_path, endian, nanoseconds):
    source = tmp_path / "feed.pcap"
    output = tmp_path / "test.npy"
    source.write_bytes(
        pcap(
            packet(b"unrelated UDP", port=12344),
            packet(mold(1, directory(3, b"TEST"), add(3, 3, 1)), vlan=True),
            packet(mold(3)),
            packet(mold(3, add(3, 4, 2, side=b"S"))),
            packet(mold(4, count=0xFFFF)),
            packet(mold(4, count=0xFFFF)),
            endian=endian,
            nanoseconds=nanoseconds,
        )
    )

    summary = convert(source, output, symbol="TEST", dst_port=12345, dst_ip="233.252.0.1")

    assert summary.source_format == "pcap"
    np.testing.assert_array_equal(
        np.load(output),
        [
            [3, 0, 1, 1_234_500, 20, 1, 0],
            [4, 0, -1, 1_234_500, 20, 2, 0],
        ],
    )


@pytest.mark.parametrize(
    ("packets", "error"),
    [
        ((mold(5, add(3, 4, 2)),), "expected 3, got 5"),
        ((mold(2, add(3, 4, 2)),), "expected 3, got 2"),
        ((mold(3, count=2),), "missing MoldUDP64 message length"),
        ((mold(3, count=0xFFFF), mold(3, add(3, 4, 2))), "after end of session"),
    ],
)
def test_pcap_rejects_corrupt_or_incomplete_sequences(tmp_path, packets, error):
    source = tmp_path / "feed.pcap"
    output = tmp_path / "test.npy"
    source.write_bytes(
        pcap(
            packet(mold(1, directory(3, b"TEST"), add(3, 3, 1))),
            *(packet(datagram) for datagram in packets),
        )
    )

    with pytest.raises(FeedFormatError, match=error):
        convert(source, output, symbol="TEST")

    assert not output.exists()


@pytest.mark.parametrize(
    ("bad_data", "error"),
    [
        (b"\x00", "truncated ITCH message length"),
        (b"\x00\x24A", "truncated ITCH message"),
        (
            framed(header(b"D", 3, 4) + struct.pack(">Q", 7)),
            "unknown order reference 7",
        ),
        (framed(add(3, 2, 2)), "timestamp moved backward"),
        (framed(add(3, 4, 1 << 63)), "signed int64"),
        (framed(add(3, 4, 2, side=b"X")), "invalid buy/sell indicator"),
        (framed(add(3, 4, 2, symbol=b"OTHER")), "symbol/locate mismatch"),
        (framed(header(b"Z", 3, 4)), "unknown ITCH message type"),
    ],
)
def test_failure_leaves_existing_output_unchanged(tmp_path, bad_data, error):
    source = tmp_path / "itch.bin"
    output = tmp_path / "session.npy"
    source.write_bytes(framed(directory(3, b"TEST"), add(3, 3, 1)) + bad_data)
    original_bytes = b"existing output"
    output.write_bytes(original_bytes)

    with pytest.raises(FeedFormatError, match=error):
        convert(source, output, symbol="TEST")

    assert output.read_bytes() == original_bytes


def test_cli_detects_symbol_without_directory_and_reports_metadata(tmp_path):
    source = tmp_path / "itch.bin"
    output = tmp_path / "session.npy"
    source.write_bytes(framed(add(3, 3, 1)))

    command = [
        sys.executable,
        "-m",
        "steppe_mm.ingest",
        str(source),
        str(output),
        "--symbol",
        "TEST",
    ]
    result = subprocess.run(command, capture_output=True, check=True, text=True)
    manifest = json.loads(result.stdout)
    assert manifest["price_currency"] == "USD"
    assert manifest["price_scale"] == 10_000
    assert manifest["rows"] == 1
    assert manifest["market_start_ns"] is None


def test_archive_cutoff_keeps_all_events_at_boundary(tmp_path):
    source = tmp_path / "bounded.itch.gz"
    output = tmp_path / "bounded.npy"
    source.write_bytes(
        gzip.compress(
            framed(directory(3, b"TEST"), add(3, 10, 1), add(3, 10, 2), add(3, 11, 3))
            + b"bad tail outside the requested interval"
        )
    )
    summary = convert(source, output, symbol="TEST", through_ns=10)
    assert summary.stopped_at_cutoff
    assert summary.through_ns == 10
    assert summary.last_timestamp_ns == 10
    assert np.load(output, allow_pickle=False)[:, 5].tolist() == [1, 2]


def test_archive_cutoff_cannot_skip_mold_transport_validation(tmp_path):
    source = tmp_path / "feed.pcap"
    source.write_bytes(pcap(packet(mold(1, add(3, 1, 1)))))
    with pytest.raises(FeedFormatError, match="timestamp-ordered ITCH archive"):
        convert(source, tmp_path / "out.npy", symbol="TEST", through_ns=2)
