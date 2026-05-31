"""
Ahabs — AI trading bot entry point.

Usage:
    python main.py              # Run full bot (scanner + Telegram approval)
    python main.py --scan-once  # Run one scan pass and exit (useful for cron/testing)
"""
import argparse
import asyncio
import threading
import time

import structlog
from rich.logging import RichHandler
import logging

from ahabs.brokers.alpaca import AlpacaBroker
from ahabs.brokers.crypto import CryptoBroker
from ahabs.brokers.forex import ForexBroker
from ahabs.db.models import MarketType, get_session_factory
from ahabs.notifications.telegram import TelegramApprovalBot
from ahabs.scanner import MarketScanner
from ahabs.trading.paper_engine import PaperTradingEngine
from config.settings import settings

logging.basicConfig(level=logging.INFO, handlers=[RichHandler(rich_tracebacks=True)])
structlog.configure(wrapper_class=structlog.make_filtering_bound_logger(logging.INFO))
log = structlog.get_logger()


def build_broker_map() -> dict:
    brokers = {}
    if settings.alpaca_api_key:
        brokers[MarketType.STOCK] = AlpacaBroker()
        brokers[MarketType.OPTIONS] = AlpacaBroker()
    if settings.binance_api_key:
        brokers[MarketType.CRYPTO] = CryptoBroker()
    if settings.oanda_api_key:
        brokers[MarketType.FOREX] = ForexBroker()
    return brokers


def run_scan_loop(scanner: MarketScanner):
    while True:
        log.info("scan_cycle_starting")
        try:
            proposals = scanner.scan_all()
            log.info("scan_cycle_complete", proposals=proposals)
        except Exception as exc:
            log.exception("scan_cycle_error", error=str(exc))
        time.sleep(settings.scan_interval_seconds)


def main():
    parser = argparse.ArgumentParser(description="Ahabs AI Trading Bot")
    parser.add_argument("--scan-once", action="store_true", help="Run one scan and exit")
    args = parser.parse_args()

    # Ensure DB tables exist
    get_session_factory()

    engine = PaperTradingEngine()
    brokers = build_broker_map()

    if not brokers:
        log.error("no_brokers_configured", hint="Set API keys in your .env file")
        return

    log.info(
        "bot_starting",
        mode=settings.trading_mode.value,
        brokers=list(brokers.keys()),
    )

    if args.scan_once:
        scanner = MarketScanner(engine, brokers, proposal_callback=None)
        proposals = scanner.scan_all()
        log.info("scan_once_complete", proposals=proposals)
        return

    # Full bot: scanner in a background thread + Telegram bot in foreground
    telegram_bot = TelegramApprovalBot(engine)

    async def notify(**kwargs):
        await telegram_bot.send_trade_proposal(**kwargs)

    def notify_sync(**kwargs):
        asyncio.run(notify(**kwargs))

    scanner = MarketScanner(engine, brokers, proposal_callback=notify_sync)

    scan_thread = threading.Thread(target=run_scan_loop, args=(scanner,), daemon=True)
    scan_thread.start()

    log.info("telegram_bot_starting", chat_id=settings.telegram_chat_id)
    telegram_bot.run()


if __name__ == "__main__":
    main()
