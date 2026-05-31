"""
Tests for the broker base abstractions and shared data structures.
These run without any live API credentials.
"""
from datetime import datetime, timezone

import pytest

from ahabs.brokers.base import OHLCV, Quote, Position, AccountInfo, BrokerBase


class TestOHLCV:
    def test_fields_accessible(self):
        ts = datetime(2024, 1, 1, tzinfo=timezone.utc)
        bar = OHLCV(timestamp=ts, open=100.0, high=105.0, low=98.0, close=103.0, volume=1_000_000)
        assert bar.open == 100.0
        assert bar.high == 105.0
        assert bar.low == 98.0
        assert bar.close == 103.0
        assert bar.volume == 1_000_000


class TestQuote:
    def test_mid_calculation(self):
        q = Quote("AAPL", bid=149.0, ask=151.0, mid=150.0, timestamp=datetime.now())
        assert q.mid == 150.0

    def test_spread_positive(self):
        q = Quote("AAPL", bid=149.0, ask=151.0, mid=150.0, timestamp=datetime.now())
        assert q.ask > q.bid


class TestPosition:
    def test_long_side(self):
        pos = Position("AAPL", 10, 140.0, 150.0, 100.0, "long")
        assert pos.side == "long"
        assert pos.unrealized_pnl == pytest.approx(100.0)

    def test_short_side(self):
        pos = Position("AAPL", 10, 160.0, 150.0, 100.0, "short")
        assert pos.side == "short"


class TestAccountInfo:
    def test_fields(self):
        acct = AccountInfo(cash=5000.0, equity=10000.0, buying_power=5000.0, currency="USD")
        assert acct.currency == "USD"
        assert acct.equity > acct.cash


class TestBrokerBaseIsAbstract:
    def test_cannot_instantiate_directly(self):
        with pytest.raises(TypeError):
            BrokerBase()

    def test_subclass_must_implement_all_methods(self):
        class PartialBroker(BrokerBase):
            def get_account(self): pass
            # missing all others

        with pytest.raises(TypeError):
            PartialBroker()
