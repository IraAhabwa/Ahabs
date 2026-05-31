import pytest

from ahabs.ai.strategy_engine import StrategyRecommendation
from ahabs.db.models import MarketType, SignalDirection
from ahabs.risk.manager import check_and_size, _round_quantity


def _long_rec(**kwargs) -> StrategyRecommendation:
    defaults = dict(
        direction=SignalDirection.LONG,
        strategy="momentum",
        confidence=0.80,
        entry_price=100.0,
        stop_loss=95.0,
        take_profit=115.0,
        risk_reward_ratio=3.0,
        rationale="test",
        technical_score=0.6,
        sentiment_score=0.3,
        news_score=0.2,
    )
    defaults.update(kwargs)
    return StrategyRecommendation(**defaults)


class TestRoundQuantity:
    def test_crypto_rounds_to_6dp(self):
        assert _round_quantity(0.1234567, MarketType.CRYPTO) == pytest.approx(0.123456, abs=1e-6)

    def test_stock_rounds_to_whole_shares(self):
        assert _round_quantity(10.9, MarketType.STOCK) == 10.0

    def test_forex_rounds_to_nearest_1000_lot(self):
        qty = _round_quantity(3500, MarketType.FOREX)
        assert qty % 1000 == 0

    def test_forex_minimum_one_lot(self):
        qty = _round_quantity(500, MarketType.FOREX)
        assert qty >= 1000


class TestCheckAndSize:
    def test_neutral_direction_fails(self):
        rec = _long_rec(direction=SignalDirection.NEUTRAL)
        result = check_and_size(rec, "AAPL", MarketType.STOCK, 100.0, 100_000, 0.0, 0)
        assert not result.passed

    def test_low_confidence_fails(self):
        rec = _long_rec(confidence=0.30)
        result = check_and_size(rec, "AAPL", MarketType.STOCK, 100.0, 100_000, 0.0, 0)
        assert not result.passed
        assert "Confidence" in result.reason

    def test_max_positions_fails(self):
        rec = _long_rec()
        result = check_and_size(rec, "AAPL", MarketType.STOCK, 100.0, 100_000, 0.0, 10)
        assert not result.passed
        assert "Max open positions" in result.reason

    def test_daily_loss_limit_fails(self):
        rec = _long_rec()
        # 6% daily loss on 100k = -6000
        result = check_and_size(rec, "AAPL", MarketType.STOCK, 100.0, 100_000, -6_000.0, 0)
        assert not result.passed
        assert "Daily loss" in result.reason

    def test_no_stop_loss_fails(self):
        rec = _long_rec(stop_loss=None)
        result = check_and_size(rec, "AAPL", MarketType.STOCK, 100.0, 100_000, 0.0, 0)
        assert not result.passed

    def test_stop_equals_entry_fails(self):
        rec = _long_rec(entry_price=100.0, stop_loss=100.0)
        result = check_and_size(rec, "AAPL", MarketType.STOCK, 100.0, 100_000, 0.0, 0)
        assert not result.passed

    def test_valid_trade_passes(self):
        rec = _long_rec()
        result = check_and_size(rec, "AAPL", MarketType.STOCK, 100.0, 100_000, 0.0, 0)
        assert result.passed
        assert result.suggested_quantity is not None
        assert result.suggested_quantity > 0

    def test_quantity_respects_max_risk_pct(self):
        rec = _long_rec(entry_price=100.0, stop_loss=90.0)  # $10 risk/unit
        result = check_and_size(rec, "AAPL", MarketType.STOCK, 100.0, 100_000, 0.0, 0)
        # max_portfolio_risk_pct=0.02 → $2000 at risk → max 200 shares
        assert result.passed
        assert result.suggested_quantity <= 200

    def test_quantity_respects_max_position_size(self):
        # Tiny stop → risk/unit is tiny → raw quantity would be huge, but capped by position size
        rec = _long_rec(entry_price=100.0, stop_loss=99.99)
        result = check_and_size(rec, "AAPL", MarketType.STOCK, 100.0, 100_000, 0.0, 0)
        assert result.passed
        # Max position = 10% of 100k = 10k → max 100 shares at $100
        assert result.suggested_quantity <= 100

    def test_position_value_correct(self):
        rec = _long_rec(entry_price=100.0, stop_loss=95.0)
        result = check_and_size(rec, "AAPL", MarketType.STOCK, 100.0, 100_000, 0.0, 0)
        assert result.passed
        expected_value = result.suggested_quantity * 100.0
        assert result.position_value == pytest.approx(expected_value, rel=0.01)
