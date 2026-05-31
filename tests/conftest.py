from datetime import datetime, timezone

import pytest

from ahabs.brokers.base import OHLCV, AccountInfo, Quote, Position


def make_candles(n: int = 100, start_price: float = 100.0, drift: float = 0.001) -> list[OHLCV]:
    """Generate synthetic OHLCV candles for testing."""
    candles = []
    price = start_price
    for i in range(n):
        open_ = price
        close = price * (1 + drift + (0.005 if i % 3 == 0 else -0.003))
        high = max(open_, close) * 1.005
        low = min(open_, close) * 0.995
        candles.append(OHLCV(
            timestamp=datetime(2024, 1, 1, tzinfo=timezone.utc),
            open=open_, high=high, low=low, close=close, volume=1_000_000,
        ))
        price = close
    return candles


def make_candles_bearish(n: int = 100) -> list[OHLCV]:
    return make_candles(n, drift=-0.003)


@pytest.fixture
def bullish_candles():
    return make_candles(200, drift=0.002)


@pytest.fixture
def bearish_candles():
    return make_candles_bearish(200)


@pytest.fixture
def flat_candles():
    return make_candles(200, drift=0.0)


@pytest.fixture
def mock_account():
    return AccountInfo(cash=100_000.0, equity=100_000.0, buying_power=100_000.0, currency="USD")


@pytest.fixture
def mock_quote():
    return Quote(
        symbol="AAPL",
        bid=149.90,
        ask=150.10,
        mid=150.00,
        timestamp=datetime(2024, 6, 1, tzinfo=timezone.utc),
    )


@pytest.fixture
def mock_positions():
    return [
        Position(
            symbol="AAPL",
            quantity=10,
            avg_entry_price=140.0,
            current_price=150.0,
            unrealized_pnl=100.0,
            side="long",
        )
    ]
