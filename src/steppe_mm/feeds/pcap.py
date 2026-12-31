"""Read one sequenced MoldUDP64 flow from a classic Ethernet PCAP."""

import struct
from collections.abc import Iterator
from typing import BinaryIO

from . import FeedFormatError, read_exact

PCAP_MAGIC = {
    b"\xd4\xc3\xb2\xa1": "<",
    b"\x4d\x3c\xb2\xa1": "<",
    b"\xa1\xb2\xc3\xd4": ">",
    b"\xa1\xb2\x3c\x4d": ">",
}
PCAPNG_MAGIC = b"\x0a\x0d\x0d\x0a"

# Keep malformed record lengths from triggering an unbounded read.
MAX_FRAME_SIZE = 4 * 1024 * 1024
MOLD_HEADER = struct.Struct(">10sQH")
END_OF_SESSION = 0xFFFF

UdpFlow = tuple[bytes, bytes, int, int]


def _frames(stream: BinaryIO) -> Iterator[bytes]:
    magic = read_exact(stream, 4, "PCAP file header")
    if magic == PCAPNG_MAGIC:
        raise FeedFormatError("PCAPNG capture requires conversion to classic PCAP")
    endian = PCAP_MAGIC.get(magic)
    if endian is None:
        raise FeedFormatError("unrecognized classic PCAP magic number")

    major, minor, _, _, snaplen, link_type = struct.unpack(
        endian + "HHIIII", read_exact(stream, 20, "PCAP file header")
    )
    if (major, minor) != (2, 4) or (link_type & 0xFFFF) != 1 or not snaplen:
        raise FeedFormatError("classic PCAP 2.4 with Ethernet link type is required")

    record = struct.Struct(endian + "IIII")
    while header := stream.read(record.size):
        if len(header) != record.size:
            raise FeedFormatError("truncated PCAP record header")
        _, _, captured_size, original_size = record.unpack(header)
        if not 0 < captured_size <= min(snaplen, original_size, MAX_FRAME_SIZE):
            raise FeedFormatError(f"invalid PCAP captured length {captured_size}")
        yield read_exact(stream, captured_size, "PCAP packet")


def _udp_payload(
    frame: bytes, *, dst_ip: bytes | None, dst_port: int | None
) -> tuple[UdpFlow, bytes] | None:
    if len(frame) < 14:
        raise FeedFormatError("truncated Ethernet frame")
    ethertype = int.from_bytes(frame[12:14], "big")
    ip_offset = 14
    while ethertype in (0x8100, 0x88A8):
        if len(frame) < ip_offset + 4:
            raise FeedFormatError("truncated Ethernet VLAN tag")
        ethertype = int.from_bytes(frame[ip_offset + 2 : ip_offset + 4], "big")
        ip_offset += 4

    if ethertype != 0x0800:
        return None
    if len(frame) < ip_offset + 20:
        raise FeedFormatError("truncated IPv4 header")
    if frame[ip_offset + 9] != 17:
        return None
    destination = frame[ip_offset + 16 : ip_offset + 20]
    if dst_ip is not None and destination != dst_ip:
        return None

    version_ihl = frame[ip_offset]
    ip_header_size = (version_ihl & 0x0F) * 4
    if version_ihl >> 4 != 4 or ip_header_size < 20:
        raise FeedFormatError("invalid IPv4 header")
    flags_and_offset = int.from_bytes(frame[ip_offset + 6 : ip_offset + 8], "big")
    if flags_and_offset & 0x3FFF:
        raise FeedFormatError("fragmented IPv4 UDP packets are unsupported")

    udp_offset = ip_offset + ip_header_size
    if len(frame) < udp_offset + 8:
        raise FeedFormatError("truncated UDP header")
    source_port, destination_port, udp_size, _ = struct.unpack_from(
        ">HHHH", frame, udp_offset
    )
    if dst_port is not None and destination_port != dst_port:
        return None
    ip_size = int.from_bytes(frame[ip_offset + 2 : ip_offset + 4], "big")
    if udp_size < 8 or ip_header_size + udp_size != ip_size:
        raise FeedFormatError("inconsistent IPv4 and UDP payload lengths")
    udp_end = udp_offset + udp_size
    if len(frame) < udp_end:
        raise FeedFormatError("truncated UDP payload")

    source = frame[ip_offset + 12 : ip_offset + 16]
    return (source, destination, source_port, destination_port), frame[
        udp_offset + 8 : udp_end
    ]


def _message_blocks(payload: bytes, count: int) -> Iterator[bytes]:
    offset = MOLD_HEADER.size
    for _ in range(count):
        if len(payload) < offset + 2:
            raise FeedFormatError("missing MoldUDP64 message length")
        length = int.from_bytes(payload[offset : offset + 2], "big")
        start = offset + 2
        offset = start + length
        if len(payload) < offset:
            raise FeedFormatError("truncated MoldUDP64 message")
        yield payload[start:offset]
    if len(payload) != offset:
        raise FeedFormatError("unexpected bytes after MoldUDP64 message blocks")


def mold_messages(
    stream: BinaryIO, *, dst_ip: bytes | None = None, dst_port: int | None = None
) -> Iterator[bytes]:
    """Read application messages in strict transport sequence, including heartbeat checks."""
    flow: UdpFlow | None = None
    session: bytes | None = None
    expected_sequence: int | None = None
    ended = False
    for frame in _frames(stream):
        udp = _udp_payload(frame, dst_ip=dst_ip, dst_port=dst_port)
        if udp is None:
            continue
        next_flow, payload = udp
        if flow is not None and flow != next_flow:
            raise FeedFormatError("multiple UDP flows match the capture filters")
        flow = next_flow
        if len(payload) < MOLD_HEADER.size:
            raise FeedFormatError(
                "short MoldUDP64 header; select the feed with --dst-ip or --dst-port"
            )

        next_session, sequence, count = MOLD_HEADER.unpack_from(payload)
        if session is not None and session != next_session:
            raise FeedFormatError("multiple MoldUDP64 sessions in one capture")
        session = next_session
        if expected_sequence is not None and sequence != expected_sequence:
            raise FeedFormatError(
                f"MoldUDP64 sequence discontinuity: expected {expected_sequence}, got {sequence}"
            )

        if count == END_OF_SESSION:
            ended = True
            count = 0
        elif ended and count:
            raise FeedFormatError("MoldUDP64 data after end of session")
        expected_sequence = sequence + count
        yield from _message_blocks(payload, count)

    if flow is None:
        raise FeedFormatError("no matching IPv4 UDP flow in capture")
