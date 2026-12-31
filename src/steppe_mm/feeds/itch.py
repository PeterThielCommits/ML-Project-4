"""Decode the visible Nasdaq TotalView-ITCH 5.0 order lifecycle."""

from collections.abc import Iterator
from enum import IntEnum
from typing import BinaryIO

from . import FeedFormatError, read_exact

# Nasdaq TotalView-ITCH 5.0, sections 1.1–1.8. Lengths exclude transport framing.
MESSAGE_LENGTHS = {
    ord("S"): 12,
    ord("R"): 39,
    ord("H"): 25,
    ord("Y"): 20,
    ord("L"): 26,
    ord("V"): 35,
    ord("W"): 12,
    ord("K"): 28,
    ord("J"): 35,
    ord("h"): 21,
    ord("A"): 36,
    ord("F"): 40,
    ord("E"): 31,
    ord("C"): 36,
    ord("X"): 23,
    ord("D"): 19,
    ord("U"): 35,
    ord("P"): 44,
    ord("Q"): 40,
    ord("B"): 19,
    ord("I"): 50,
    ord("N"): 20,
    ord("O"): 48,
}

ADD_TYPES = b"AF"
UPDATE_TYPES = b"ECXDU"
NANOSECONDS_PER_DAY = 86_400_000_000_000
MAX_ORDER_ID = (1 << 63) - 1

TapeRow = tuple[int, int, int, int, int, int, int]


class EventKind(IntEnum):
    ADD = 0
    CANCEL = 1
    DELETE = 2
    EXECUTE = 3
    REPLACE = 4


def framed_messages(stream: BinaryIO) -> Iterator[bytes]:
    """Read a historical binary file of unsigned big-endian length-prefixed records."""
    while prefix := stream.read(2):
        if len(prefix) != 2:
            raise FeedFormatError("truncated ITCH message length")
        length = int.from_bytes(prefix, "big")
        if length == 0:
            raise FeedFormatError("zero-length ITCH message")
        yield read_exact(stream, length, "ITCH message")


def _order_id(raw: bytes) -> int:
    order_id = int.from_bytes(raw, "big")
    if not 0 < order_id <= MAX_ORDER_ID:
        raise FeedFormatError("order reference must fit in a positive signed int64")
    return order_id


class ItchDecoder:
    """Select one symbol and track enough live-order state to reject an invalid tape."""

    def __init__(self, symbol: str):
        self.symbol = symbol.encode("ascii").ljust(8)
        self.locate: int | None = None
        self.directories: dict[int, bytes] = {}
        self.unrouted_updates: set[int] = set()
        self.live: dict[int, int] = {}
        self.first_timestamp: int | None = None
        self.last_timestamp: int | None = None
        self.market_start: int | None = None
        self.market_end: int | None = None
        self.start_of_messages = False
        self.end_of_messages = False

    def consume(self, message: bytes) -> TapeRow | None:
        if not message:
            raise FeedFormatError("zero-length ITCH message")
        code = message[0]
        expected_length = MESSAGE_LENGTHS.get(code)
        if expected_length is None:
            raise FeedFormatError(f"unknown ITCH message type {message[:1]!r}")
        if len(message) != expected_length:
            raise FeedFormatError(
                f"ITCH {message[:1]!r} length must be {expected_length}, got {len(message)}"
            )
        if self.end_of_messages:
            raise FeedFormatError("ITCH message after end of messages")

        if code == ord("S"):
            self._system_event(message)
            return None

        is_add = code in ADD_TYPES
        is_directory = code == ord("R")
        if not (is_add or is_directory or code in UPDATE_TYPES):
            return None

        locate = int.from_bytes(message[1:3], "big")
        if is_directory:
            stock = message[11:19]
            if self.directories.setdefault(locate, stock) != stock:
                raise FeedFormatError("conflicting entries for a stock locate")
            self._route(locate, stock)
            return None
        if is_add:
            stock = message[24:32]
            if self.directories.get(locate, stock) != stock:
                raise FeedFormatError("add symbol/locate mismatch with stock directory")
            self._route(locate, stock)
        elif self.locate is None:
            self.unrouted_updates.add(locate)

        if self.locate != locate:
            return None

        timestamp = self._timestamp(message)
        if self.last_timestamp is not None and timestamp < self.last_timestamp:
            raise FeedFormatError("selected symbol timestamp moved backward")

        order_id = _order_id(message[11:19])
        row = (
            self._add(message, timestamp, order_id)
            if is_add
            else self._update(message, timestamp, order_id)
        )
        if self.first_timestamp is None:
            self.first_timestamp = timestamp
        self.last_timestamp = timestamp
        return row

    def _route(self, locate: int, stock: bytes) -> None:
        if self.locate == locate and stock != self.symbol:
            raise FeedFormatError("symbol/locate mismatch in selected book")
        if stock == self.symbol:
            if locate == 0 or (self.locate is not None and self.locate != locate):
                raise FeedFormatError(
                    "invalid or conflicting stock locate for selected symbol"
                )
            if locate in self.unrouted_updates:
                raise FeedFormatError(
                    "order updates preceded identification of selected symbol"
                )
            self.locate = locate

    @staticmethod
    def _timestamp(message: bytes) -> int:
        time_ns = int.from_bytes(message[5:11], "big")
        if time_ns >= NANOSECONDS_PER_DAY:
            raise FeedFormatError("ITCH timestamp is outside the trading day")
        return time_ns

    def _system_event(self, message: bytes) -> None:
        event = message[11:12]
        if event == b"O":
            if self.start_of_messages or self.first_timestamp is not None:
                raise FeedFormatError("multiple ITCH trading sessions in one input")
            self.start_of_messages = True
        elif event == b"Q":
            if self.market_start is not None:
                raise FeedFormatError("multiple ITCH market-open events in one input")
            self.market_start = self._timestamp(message)
        elif event == b"M":
            if self.market_end is not None:
                raise FeedFormatError("multiple ITCH market-close events in one input")
            self.market_end = self._timestamp(message)
        elif event == b"C":
            self.end_of_messages = True

    def _add(self, message: bytes, timestamp: int, order_id: int) -> TapeRow:
        side_byte = message[19:20]
        if side_byte not in (b"B", b"S"):
            raise FeedFormatError("invalid buy/sell indicator")
        side = 1 if side_byte == b"B" else -1
        qty = int.from_bytes(message[20:24], "big")
        price = int.from_bytes(message[32:36], "big")
        self._insert(order_id, qty, price)
        return timestamp, EventKind.ADD, side, price, qty, order_id, 0

    def _insert(self, order_id: int, qty: int, price: int) -> None:
        if order_id in self.live:
            raise FeedFormatError(f"duplicate live order reference {order_id}")
        if not qty or not price:
            raise FeedFormatError("displayed quantity and price must be positive")
        self.live[order_id] = qty

    def _update(self, message: bytes, timestamp: int, order_id: int) -> TapeRow:
        available = self.live.get(order_id)
        if available is None:
            raise FeedFormatError(f"unknown order reference {order_id}")
        code = message[0]
        if code == ord("D"):
            del self.live[order_id]
            return timestamp, EventKind.DELETE, 0, 0, 0, order_id, 0
        if code == ord("U"):
            new_id = _order_id(message[19:27])
            qty = int.from_bytes(message[27:31], "big")
            price = int.from_bytes(message[31:35], "big")
            self._insert(new_id, qty, price)
            del self.live[order_id]
            return timestamp, EventKind.REPLACE, 0, price, qty, order_id, new_id

        qty = int.from_bytes(message[19:23], "big")
        if not 0 < qty <= available:
            raise FeedFormatError(
                f"invalid quantity {qty} for order {order_id} with {available} open"
            )

        kind = EventKind.CANCEL if code == ord("X") else EventKind.EXECUTE
        if code == ord("C"):
            printable = message[31:32]
            if printable not in (b"Y", b"N"):
                raise FeedFormatError("invalid execution printable flag")
            if printable == b"N":
                # Remove the displayed shares without inferring a shadow fill from a bulk print.
                kind = EventKind.CANCEL

        if qty == available:
            del self.live[order_id]
        else:
            self.live[order_id] = available - qty
        return timestamp, kind, 0, 0, qty, order_id, 0
