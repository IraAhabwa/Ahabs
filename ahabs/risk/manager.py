from dataclasses import dataclass
from typing import Optional

import structlog

from ahabs.ai.strategy_engine import StrategyRecommendation
from ahabs.db.models import MarketType, SignalDirection
from config.settings import settings

log = structlog.get_logger()


@dataclass
class RiskCheck:
    passed: bool
    reason: str
    suggested_quantity: Optional[float] = None
    position_value: Optional[float] = None


def check_and_size(
    recommendation: StrategyRecommendation,
    symbol: str,
    market: MarketType,
    current_price: float,
    portfolio_equity: float,
    daily_pnl: float,
    open_position_count: int,
) -> RiskCheck:
    """
    Apply risk rules. Returns RiskCheck.passed=False if the trade should be blocked.
    On pass, returns the position quantity sized to the portfolio risk rules.
    """
    if recommendation.direction == SignalDirection.NEUTRAL:
        return RiskCheck(passed=False, reason="AI returned neutral direction")

    if recommendation.confidence < settings.min_signal_confidence:
        return RiskCheck(
            passed=False,
            reason=f"Confidence {recommendation.confidence:.2f} below threshold {settings.min_signal_confidence}",
        )

    if open_position_count >= settings.max_open_positions:
        return RiskCheck(
            passed=False,
            reason=f"Max open positions reached ({settings.max_open_positions})",
        )

    daily_loss_pct = abs(min(daily_pnl, 0)) / portfolio_equity if portfolio_equity else 0
    if daily_loss_pct >= settings.max_daily_loss_pct:
        return RiskCheck(
            passed=False,
            reason=f"Daily loss limit reached ({daily_loss_pct:.1%} >= {settings.max_daily_loss_pct:.1%})",
        )

    if not recommendation.stop_loss:
        return RiskCheck(passed=False, reason="No stop-loss set — trade blocked by risk manager")

    risk_per_unit = abs(current_price - recommendation.stop_loss)
    if risk_per_unit <= 0:
        return RiskCheck(passed=False, reason="Stop-loss equals entry price")

    # Position size: risk no more than max_portfolio_risk_pct of equity per trade
    dollar_risk = portfolio_equity * settings.max_portfolio_risk_pct
    raw_quantity = dollar_risk / risk_per_unit

    # Also cap by max position size as % of equity
    max_position_value = portfolio_equity * settings.max_position_size_pct
    max_quantity_by_size = max_position_value / current_price

    quantity = min(raw_quantity, max_quantity_by_size)

    if quantity <= 0:
        return RiskCheck(passed=False, reason="Calculated quantity is zero or negative")

    quantity = _round_quantity(quantity, market)
    position_value = quantity * current_price

    log.info(
        "risk_check_passed",
        symbol=symbol,
        quantity=quantity,
        position_value=position_value,
        risk_per_unit=risk_per_unit,
        dollar_risk=dollar_risk,
    )

    return RiskCheck(passed=True, reason="All checks passed", suggested_quantity=quantity, position_value=position_value)


def _round_quantity(quantity: float, market: MarketType) -> float:
    """Round quantity to market-appropriate precision."""
    if market == MarketType.CRYPTO:
        return round(quantity, 6)
    if market == MarketType.FOREX:
        return float(int(quantity / 1000) * 1000) or 1000.0  # round to nearest lot
    return float(int(quantity))  # stocks/options: whole shares
