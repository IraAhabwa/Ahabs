import pytest

from ahabs.ai.strategy_engine import StrategyRecommendation
from ahabs.db.models import MarketType, OrderStatus, SignalDirection, get_session_factory, Order
from ahabs.risk.manager import RiskCheck
from ahabs.trading.paper_engine import PaperTradingEngine, _INITIAL_CASH
from config.settings import settings


@pytest.fixture(autouse=True)
def in_memory_db(monkeypatch):
    """Redirect all DB operations to an in-memory SQLite for test isolation."""
    monkeypatch.setattr(settings, "database_url", "sqlite:///:memory:")


@pytest.fixture
def engine():
    return PaperTradingEngine()


def _long_rec() -> StrategyRecommendation:
    return StrategyRecommendation(
        direction=SignalDirection.LONG,
        strategy="momentum",
        confidence=0.80,
        entry_price=100.0,
        stop_loss=92.0,
        take_profit=120.0,
        risk_reward_ratio=2.5,
        rationale="test rationale",
        technical_score=0.6,
        sentiment_score=0.3,
        news_score=0.2,
    )


def _short_rec() -> StrategyRecommendation:
    rec = _long_rec()
    rec.direction = SignalDirection.SHORT
    return rec


def _risk_check(qty: float = 10.0) -> RiskCheck:
    return RiskCheck(passed=True, reason="ok", suggested_quantity=qty, position_value=qty * 100.0)


class TestGetPortfolio:
    def test_fresh_engine_returns_initial_cash(self, engine):
        p = engine.get_portfolio()
        assert p["cash"] == _INITIAL_CASH
        assert p["equity"] == _INITIAL_CASH
        assert p["open_positions_value"] == 0.0

    def test_fresh_engine_has_empty_positions(self, engine):
        p = engine.get_portfolio()
        assert p["positions"] == {}


class TestCreateSignal:
    def test_returns_positive_integer_id(self, engine):
        sig_id = engine.create_signal("AAPL", MarketType.STOCK, _long_rec())
        assert isinstance(sig_id, int)
        assert sig_id > 0

    def test_second_signal_has_higher_id(self, engine):
        id1 = engine.create_signal("AAPL", MarketType.STOCK, _long_rec())
        id2 = engine.create_signal("TSLA", MarketType.STOCK, _long_rec())
        assert id2 > id1


class TestCreatePendingOrder:
    def test_order_is_pending_approval(self, engine):
        sig_id = engine.create_signal("AAPL", MarketType.STOCK, _long_rec())
        order_id = engine.create_pending_order(sig_id, "AAPL", MarketType.STOCK, _long_rec(), _risk_check())
        orders = engine.get_pending_orders()
        assert any(o.id == order_id for o in orders)

    def test_order_has_correct_quantity(self, engine):
        sig_id = engine.create_signal("AAPL", MarketType.STOCK, _long_rec())
        order_id = engine.create_pending_order(sig_id, "AAPL", MarketType.STOCK, _long_rec(), _risk_check(qty=15.0))
        orders = engine.get_pending_orders()
        order = next(o for o in orders if o.id == order_id)
        assert order.quantity == 15.0

    def test_short_order_has_sell_side(self, engine):
        sig_id = engine.create_signal("AAPL", MarketType.STOCK, _short_rec())
        order_id = engine.create_pending_order(sig_id, "AAPL", MarketType.STOCK, _short_rec(), _risk_check())
        orders = engine.get_pending_orders()
        order = next(o for o in orders if o.id == order_id)
        assert order.side.value == "sell"


class TestApproveOrder:
    def test_approve_reduces_cash(self, engine):
        sig_id = engine.create_signal("AAPL", MarketType.STOCK, _long_rec())
        order_id = engine.create_pending_order(sig_id, "AAPL", MarketType.STOCK, _long_rec(), _risk_check(10))
        engine.approve_order(order_id, current_price=100.0)
        p = engine.get_portfolio()
        assert p["cash"] == pytest.approx(_INITIAL_CASH - 1000.0)

    def test_approve_updates_position(self, engine):
        sig_id = engine.create_signal("AAPL", MarketType.STOCK, _long_rec())
        order_id = engine.create_pending_order(sig_id, "AAPL", MarketType.STOCK, _long_rec(), _risk_check(10))
        engine.approve_order(order_id, current_price=100.0)
        p = engine.get_portfolio()
        assert "AAPL" in p["positions"]
        assert p["positions"]["AAPL"]["quantity"] == pytest.approx(10.0)

    def test_approve_marks_order_filled(self, engine):
        sig_id = engine.create_signal("AAPL", MarketType.STOCK, _long_rec())
        order_id = engine.create_pending_order(sig_id, "AAPL", MarketType.STOCK, _long_rec(), _risk_check(10))
        engine.approve_order(order_id, current_price=100.0)
        pending = engine.get_pending_orders()
        assert not any(o.id == order_id for o in pending)

    def test_approve_returns_false_for_unknown_order(self, engine):
        result = engine.approve_order(9999, current_price=100.0)
        assert result is False

    def test_approve_fails_with_insufficient_cash(self, engine):
        # Very large quantity to exhaust cash
        sig_id = engine.create_signal("AAPL", MarketType.STOCK, _long_rec())
        order_id = engine.create_pending_order(
            sig_id, "AAPL", MarketType.STOCK, _long_rec(), _risk_check(qty=100_000)
        )
        result = engine.approve_order(order_id, current_price=100.0)
        assert result is False

    def test_double_approve_returns_false(self, engine):
        sig_id = engine.create_signal("AAPL", MarketType.STOCK, _long_rec())
        order_id = engine.create_pending_order(sig_id, "AAPL", MarketType.STOCK, _long_rec(), _risk_check(5))
        engine.approve_order(order_id, current_price=100.0)
        result = engine.approve_order(order_id, current_price=100.0)
        assert result is False


class TestRejectOrder:
    def test_reject_removes_from_pending(self, engine):
        sig_id = engine.create_signal("AAPL", MarketType.STOCK, _long_rec())
        order_id = engine.create_pending_order(sig_id, "AAPL", MarketType.STOCK, _long_rec(), _risk_check())
        engine.reject_order(order_id, reason="Too risky")
        pending = engine.get_pending_orders()
        assert not any(o.id == order_id for o in pending)

    def test_reject_does_not_alter_cash(self, engine):
        sig_id = engine.create_signal("AAPL", MarketType.STOCK, _long_rec())
        order_id = engine.create_pending_order(sig_id, "AAPL", MarketType.STOCK, _long_rec(), _risk_check(10))
        engine.reject_order(order_id)
        p = engine.get_portfolio()
        assert p["cash"] == _INITIAL_CASH

    def test_reject_unknown_order_returns_false(self, engine):
        result = engine.reject_order(9999)
        assert result is False
