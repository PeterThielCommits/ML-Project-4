"""Historical exchange feed parsing."""

from typing import BinaryIO


class FeedFormatError(ValueError):
    """The input cannot be converted to a reliable replay tape."""


def read_exact(stream: BinaryIO, size: int, description: str) -> bytes:
    data = stream.read(size)
    if len(data) != size:
        raise FeedFormatError(f"truncated {description}")
    return data
