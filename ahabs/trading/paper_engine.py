"""
Paper trading engine — simulates order execution with a virtual portfolio.
All state is persisted to SQLite so it survives restarts.
"""
from datetime import datetime, timezone
from typing import Optional

import structlog

from ahabs.ai.strategy_engine import StrategyRecommendation
from ahabs.db.models import (
    MarketType, Order, OrderSide, OrderStatus, Portfolio,
    Signal, SignalDirection, get_session_factory,
)
from ahabs.risk.manager import RiskCheck

log = structlog.get_logger()

_INITIAL_CASH = 100_000.0  # paper trading starting capital


class PaperTradingEngine:
    def __init__(self):
        self._Session = get_session_factory()

    def get_portfolio(self) -> dict:
        with self._Session() as session:
            snapshot = (
                session.query(Portfolio)
                .order_by(Portfolio.recorded_at.desc())
                .first()
            )
            if snapshot is None:
                return {
                    "cash": _INITIAL_CASH,
                    "equity": _INITIAL_CASH,
                    "open_positions_value": 0.0,
                    "daily_pnl": 0.0,
                    "total_pnl": 0.0,
                    "positions": {},
                }
            return {
                "cash": snapshot.cash,
                "equity": snapshot.equity,
                "open_positions_value": snapshot.open_positions_value,
                "daily_pnl": snapshot.daily_pnl,
                "total_pnl": snapshot.total_pnl,
                "positions": snapshot.positions or {},
            }

    def create_signal(
        self,
        symbol: str,
        market: MarketType,
        recommendation: StrategyRecommendation,
    ) -> int:
        """Persist a signal to DB and return its ID."""
        with self._Session() as session:
            sig = Signal(
                symbol=symbol,
                market=market,
                direction=recommendation.direction,
                confidence=recommendation.confidence,
                strategy=recommendation.strategy,
                technical_score=recommendation.technical_score,
                sentiment_score=recommendation.sentiment_score,
                news_score=recommendation.news_score,
                ai_rationale=recommendation.rationale,
                ai_suggested_entry=recommendation.entry_price,
                ai_suggested_stop=recommendation.stop_loss,
                ai_suggested_target=recommendation.take_profit,
                ai_risk_reward_ratio=recommendation.risk_reward_ratio,
            )
            session.add(sig)
            session.commit()
            session.refresh(sig)
            return sig.id

    def create_pending_order(
        self,
        signal_id: int,
        symbol: str,
        market: MarketType,
        recommendation: StrategyRecommendation,
        risk_check: RiskCheck,
    ) -> int:
        """Create an order in PENDING_APPROVAL state. Returns order ID."""
        side = OrderSide.BUY if recommendation.direction == SignalDirection.LONG else OrderSide.SELL
        with self._Session() as session:
            order = Order(
                signal_id=signal_id,
                symbol=symbol,
                market=market,
                side=side,
                quantity=risk_check.suggested_quantity,
                entry_price=recommendation.entry_price,
                stop_loss=recommendation.stop_loss,
                take_profit=recommendation.take_profit,
                status=OrderStatus.PENDING_APPROVAL,
            )
            session.add(order)
            session.commit()
            session.refresh(order)
            return order.id

    def approve_order(self, order_id: int, current_price: float, approved_by: str = "human") -> bool:
        """Simulate fill at current market price."""
        with self._Session() as session:
            order = session.get(Order, order_id)
            if not order or order.status != OrderStatus.PENDING_APPROVAL:
                log.warning("approve_order_invalid", order_id=order_id)
                return False

            portfolio = self.get_portfolio()
            fill_price = current_price
            cost = fill_price * order.quantity

            if order.side == OrderSide.BUY:
                if portfolio["cash"] < cost:
                    order.status = OrderStatus.FAILED
                    order.rejection_reason = "Insufficient cash"
                    session.commit()
                    return False
                portfolio["cash"] -= cost
            else:
                portfolio["cash"] += cost

            # Update positions
            positions = portfolio["positions"]
            pos = positions.get(order.symbol, {"quantity": 0, "avg_price": 0, "side": "long"})
            if order.side == OrderSide.BUY:
                total_qty = pos["quantity"] + order.quantity
                pos["avg_price"] = (
                    (pos["avg_price"] * pos["quantity"] + fill_price * order.quantity) / total_qty
                    if total_qty else fill_price
                )
                pos["quantity"] = total_qty
                pos["side"] = "long"
            else:
                pos["quantity"] = max(pos["quantity"] - order.quantity, 0)
            positions[order.symbol] = pos

            open_value = sum(
                p["quantity"] * fill_price
                for p in positions.values()
                if p["quantity"] > 0
            )

            order.status = OrderStatus.FILLED
            order.fill_price = fill_price
            order.fill_time = datetime.now(tz=timezone.utc)
            order.approved_by = approved_by
            session.commit()

            self._snapshot_portfolio(
                cash=portfolio["cash"],
                equity=portfolio["cash"] + open_value,
                open_positions_value=open_value,
                positions=positions,
            )
            log.info("order_filled", order_id=order_id, fill_price=fill_price, quantity=order.quantity)
            return True

    def reject_order(self, order_id: int, reason: str = "") -> bool:
        with self._Session() as session:
            order = session.get(Order, order_id)
            if not order:
                return False
            order.status = OrderStatus.REJECTED
            order.rejection_reason = reason
            session.commit()
            return True

    def _snapshot_portfolio(self, cash: float, equity: float, open_positions_value: float, positions: dict):
        with self._Session() as session:
            total_pnl = equity - _INITIAL_CASH
            snapshot = Portfolio(
                cash=cash,
                equity=equity,
                open_positions_value=open_positions_value,
                total_pnl=total_pnl,
                positions=positions,
            )
            session.add(snapshot)
            session.commit()

    def get_pending_orders(self) -> list[Order]:
        with self._Session() as session:
            return session.query(Order).filter(Order.status == OrderStatus.PENDING_APPROVAL).all()
