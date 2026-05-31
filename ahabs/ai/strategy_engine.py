import json
from dataclasses import dataclass
from typing import Optional

import anthropic
import structlog

from ahabs.analysis.technical import TechnicalSignal
from ahabs.data.news.aggregator import NewsArticle
from ahabs.db.models import MarketType, SignalDirection
from config.settings import settings
from .prompts import STRATEGY_SYSTEM, STRATEGY_USER_TEMPLATE

log = structlog.get_logger()


@dataclass
class StrategyRecommendation:
    direction: SignalDirection
    strategy: str
    confidence: float
    entry_price: Optional[float]
    stop_loss: Optional[float]
    take_profit: Optional[float]
    risk_reward_ratio: Optional[float]
    rationale: str
    technical_score: float
    sentiment_score: float
    news_score: float


def build_recommendation(
    symbol: str,
    market: MarketType,
    current_price: float,
    technical: TechnicalSignal,
    news_articles: list[NewsArticle],
    news_score: float,
    social_score: float,
    cash: float,
    open_positions: int,
    timeframe: str = "1d",
) -> StrategyRecommendation:
    """Ask Claude to analyse all signals and return a trading recommendation."""
    headlines = "\n".join(
        f"- [{a.sentiment_score:+.2f}] {a.headline[:120]}"
        for a in news_articles[:5]
    ) or "No recent news found."

    prompt = STRATEGY_USER_TEMPLATE.format(
        symbol=symbol,
        market=market.value,
        price=current_price,
        timeframe=timeframe,
        tech_score=f"{technical.score:+.3f}",
        trend=technical.trend,
        rsi=f"{technical.rsi:.1f}",
        macd_signal=technical.macd_signal,
        bb_position=technical.bb_position,
        ema_alignment=technical.ema_alignment,
        support=technical.support,
        resistance=technical.resistance,
        atr=f"{technical.atr:.5f}",
        news_score=f"{news_score:+.3f}",
        headlines=headlines,
        social_score=f"{social_score:+.3f}",
        cash=f"{cash:,.2f}",
        open_positions=open_positions,
        max_position_pct=int(settings.max_position_size_pct * 100),
    )

    client = anthropic.Anthropic(api_key=settings.anthropic_api_key)
    response = client.messages.create(
        model="claude-opus-4-8",
        max_tokens=1024,
        system=STRATEGY_SYSTEM,
        messages=[{"role": "user", "content": prompt}],
    )

    raw = response.content[0].text.strip()
    log.debug("ai_raw_response", symbol=symbol, raw=raw[:300])

    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        log.error("ai_json_parse_failed", error=str(exc), raw=raw)
        return _neutral_recommendation(technical.score, news_score, social_score)

    direction_map = {
        "long": SignalDirection.LONG,
        "short": SignalDirection.SHORT,
        "neutral": SignalDirection.NEUTRAL,
    }
    direction = direction_map.get(data.get("direction", "neutral"), SignalDirection.NEUTRAL)

    return StrategyRecommendation(
        direction=direction,
        strategy=data.get("strategy", "unknown"),
        confidence=float(data.get("confidence", 0.0)),
        entry_price=data.get("entry_price"),
        stop_loss=data.get("stop_loss"),
        take_profit=data.get("take_profit"),
        risk_reward_ratio=data.get("risk_reward_ratio"),
        rationale=data.get("rationale", ""),
        technical_score=technical.score,
        sentiment_score=social_score,
        news_score=news_score,
    )


def _neutral_recommendation(
    tech_score: float, news_score: float, social_score: float
) -> StrategyRecommendation:
    return StrategyRecommendation(
        direction=SignalDirection.NEUTRAL,
        strategy="none",
        confidence=0.0,
        entry_price=None,
        stop_loss=None,
        take_profit=None,
        risk_reward_ratio=None,
        rationale="AI analysis failed; defaulting to neutral.",
        technical_score=tech_score,
        sentiment_score=social_score,
        news_score=news_score,
    )
