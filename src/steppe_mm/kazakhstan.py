"""Use dated National Bank of Kazakhstan FX rates to anchor synthetic price levels."""

from __future__ import annotations

import argparse
import hashlib
import json
import xml.etree.ElementTree as ET
from datetime import date
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen

_ENDPOINT = "https://nationalbank.kz/rss/get_rates.cfm"
_MAX_XML_BYTES = 256_000


def source_url(on_date: date) -> str:
    return f"{_ENDPOINT}?{urlencode({'fdate': on_date.strftime('%d.%m.%Y')})}"


def parse_context(payload: bytes, on_date: date, currency: str, tick_tiyn: int = 1) -> dict:
    """Extract a positive rate and a tick-aligned synthetic anchor in tiyn."""
    currency = currency.upper()
    if not currency.isascii() or len(currency) != 3 or not currency.isalpha():
        raise ValueError("currency must be a three-letter code")
    if not isinstance(tick_tiyn, int) or tick_tiyn < 1:
        raise ValueError("tick_tiyn must be a positive integer")
    upper = payload.upper()
    if len(payload) > _MAX_XML_BYTES or b"<!DOCTYPE" in upper or b"<!ENTITY" in upper:
        raise ValueError("the official rate response must be a modest, plain XML document")
    try:
        root = ET.fromstring(payload.decode("utf-8-sig"))
    except (ET.ParseError, UnicodeError) as exc:
        raise ValueError("invalid National Bank rate XML") from exc
    if root.tag != "rates" or root.findtext("date") != on_date.strftime("%d.%m.%Y"):
        raise ValueError("the response date does not match the requested date")

    matches = [entry for entry in root.findall("item") if entry.findtext("title") == currency]
    if len(matches) != 1:
        raise ValueError(f"expected one official rate for {currency}")
    entry = matches[0]
    try:
        rate = Decimal(entry.findtext("description", ""))
        quantity = int(entry.findtext("quant", ""))
        if not rate.is_finite() or rate <= 0 or quantity < 1:
            raise ValueError
        kzt_per_unit = rate / quantity
        anchor = (
            int((kzt_per_unit * 100 / tick_tiyn).to_integral_value(rounding=ROUND_HALF_UP))
            * tick_tiyn
        )
    except (InvalidOperation, ValueError, OverflowError) as exc:
        raise ValueError(f"invalid official rate or quantity for {currency}") from exc
    if anchor < 32 * tick_tiyn:
        raise ValueError("the selected rate and tick leave insufficient synthetic price headroom")

    return {
        "anchor_type": "official_daily_reference_for_synthetic_replay",
        "date": on_date.isoformat(),
        "currency": currency,
        "official_rate_kzt": str(rate),
        "official_rate_quantity": quantity,
        "kzt_per_unit": str(kzt_per_unit),
        "initial_mid_tiyn": anchor,
        "tick_size_tiyn": tick_tiyn,
        "source_url": source_url(on_date),
        "xml_sha256": hashlib.sha256(payload).hexdigest(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--date", required=True, type=date.fromisoformat)
    parser.add_argument("--currency", default="USD")
    parser.add_argument("--tick-tiyn", type=int, default=1, dest="tick_tiyn")
    parser.add_argument("--xml", type=Path, help="saved official response for an offline run")
    args = parser.parse_args()
    try:
        if args.xml is None:
            with urlopen(source_url(args.date), timeout=15) as response:
                payload = response.read(_MAX_XML_BYTES + 1)
        else:
            with args.xml.open("rb") as response:
                payload = response.read(_MAX_XML_BYTES + 1)
        result = parse_context(payload, args.date, args.currency, args.tick_tiyn)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
