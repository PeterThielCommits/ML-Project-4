from datetime import date

import pytest

from steppe_mm.kazakhstan import parse_context


def test_official_currency_quantity_and_tick_alignment():
    payload = b"""<rates><date>15.01.2025</date>
      <item><title>USD</title><description>5302.4</description><quant>10</quant></item>
      </rates>"""
    values = parse_context(payload, date(2025, 1, 15), "usd", 5)
    assert values["official_rate_quantity"] == 10
    assert values["kzt_per_unit"] == "530.24"
    assert values["initial_mid_tiyn"] == 53_025
    assert values["source_url"].endswith("fdate=15.01.2025")
    assert len(values["xml_sha256"]) == 64


def test_rate_response_must_match_date_and_contain_no_dtd():
    with pytest.raises(ValueError, match="date"):
        parse_context(b"<rates><date>16.01.2025</date></rates>", date(2025, 1, 15), "USD")
    with pytest.raises(ValueError, match="plain XML"):
        parse_context(b"<!DOCTYPE rates><rates/>", date(2025, 1, 15), "USD")
