"""
Market scanner — runs on a schedule, analyses each watchlist symbol,
and surfaces high-confidence trade proposals for human approval.
"""
from dataclasses import dataclass
from typing import Optional

import structlog

from ahabs.analysis.technical import analyse as technical_analyse
from ahabs.ai.strategy_engine import build_recommendation
from ahabs.data.news.aggregator import fetch_news, aggregate_news_sentiment
from ahabs.data.sentiment.reddit import fetch_reddit_sentiment
from ahabs.db.models import MarketType
from ahabs.risk.manager import check_and_size
from ahabs.trading.paper_engine import PaperTradingEngine
from config.settings import settings

log = structlog.get_logger()


@dataclass
class WatchlistEntry:
    symbol: str
    market: MarketType
    news_query: str         # search query for news aggregator
    reddit_market: str      # which subreddit bucket to use


# Default watchlist — extend as needed
DEFAULT_WATCHLIST: list[WatchlistEntry] = [
    WatchlistEntry("AAPL", MarketType.STOCK, "Apple stock AAPL", "stock"),
    WatchlistEntry("TSLA", MarketType.STOCK, "Tesla TSLA stock", "stock"),
    WatchlistEntry("SPY", MarketType.STOCK, "S&P 500 SPY ETF", "stock"),
    WatchlistEntry("BTC/USDT", MarketType.CRYPTO, "Bitcoin BTC crypto", "crypto"),
    WatchlistEntry("ETH/USDT", MarketType.CRYPTO, "Ethereum ETH crypto", "crypto"),
    WatchlistEntry("EUR/USD", MarketType.FOREX, "EUR USD forex", "forex"),
]


class MarketScanner:
    def __init__(
        self,
        engine: PaperTradingEngine,
        broker_map: dict,   # MarketType -> BrokerBase instance
        proposal_callback,  # async callable(order_id, order, signal) for notifications
        watchlist: Optional[list[WatchlistEntry]] = None,
    ):
        self._engine = engine
        self._brokers = broker_map
        self._notify = proposal_callback
        self._watchlist = watchlist or DEFAULT_WATCHLIST

    def scan_all(self) -> int:
        """Scan every watchlist entry. Returns number of proposals generated."""
        portfolio = self._engine.get_portfolio()
        proposals = 0
        for entry in self._watchlist:
            try:
                generated = self._scan_symbol(entry, portfolio)
                if generated:
                    proposals += 1
            except Exception as exc:
                log.exception("scan_symbol_failed", symbol=entry.symbol, error=str(exc))
        return proposals

    def _scan_symbol(self, entry: WatchlistEntry, portfolio: dict) -> bool:
        broker = self._brokers.get(entry.market)
        if not broker:
            log.warning("no_broker_for_market", market=entry.market)
            return False

        log.info("scanning_symbol", symbol=entry.symbol, market=entry.market.value)

        # 1. Fetch OHLCV
        candles = broker.get_ohlcv(entry.symbol, timeframe="1d", limit=200)
        if len(candles) < 30:
            log.warning("insufficient_candles", symbol=entry.symbol, count=len(candles))
            return False

        # 2. Technical analysis
        technical = technical_analyse(entry.symbol, candles)

        # 3. News + sentiment
        news_articles = fetch_news(entry.news_query, [entry.symbol], lookback_hours=24)
        news_score = aggregate_news_sentiment(news_articles)
        social_score = fetch_reddit_sentiment([entry.symbol], market=entry.reddit_market)

        # 4. Current price
        quote = broker.get_quote(entry.symbol)
        current_price = quote.mid

        # 5. AI recommendation
        open_positions = len([v for v in portfolio["positions"].values() if v.get("quantity", 0) > 0])
        recommendation = build_recommendation(
            symbol=entry.symbol,
            market=entry.market,
            current_price=current_price,
            technical=technical,
            news_articles=news_articles,
            news_score=news_score,
            social_score=social_score,
            cash=portfolio["cash"],
            open_positions=open_positions,
        )

        log.info(
            "ai_recommendation",
            symbol=entry.symbol,
            direction=recommendation.direction.value,
            confidence=recommendation.confidence,
            strategy=recommendation.strategy,
        )

        # 6. Risk check
        risk = check_and_size(
            recommendation=recommendation,
            symbol=entry.symbol,
            market=entry.market,
            current_price=current_price,
            portfolio_equity=portfolio["equity"],
            daily_pnl=portfolio["daily_pnl"],
            open_position_count=open_positions,
        )

        if not risk.passed:
            log.info("risk_check_failed", symbol=entry.symbol, reason=risk.reason)
            return False

        # 7. Persist signal & create pending order
        signal_id = self._engine.create_signal(entry.symbol, entry.market, recommendation)
        order_id = self._engine.create_pending_order(
            signal_id, entry.symbol, entry.market, recommendation, risk
        )

        log.info("proposal_created", symbol=entry.symbol, order_id=order_id)

        # 8. Notify for approval
        if self._notify:
            self._notify(
                order_id=order_id,
                symbol=entry.symbol,
                market=entry.market.value,
                direction=recommendation.direction.value,
                strategy=recommendation.strategy,
                confidence=recommendation.confidence,
                entry=recommendation.entry_price or current_price,
                stop_loss=recommendation.stop_loss,
                take_profit=recommendation.take_profit,
                risk_reward=recommendation.risk_reward_ratio or 0.0,
                quantity=risk.suggested_quantity,
                position_value=risk.position_value,
                rationale=recommendation.rationale,
            )
        return True
