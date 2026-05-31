from datetime import datetime, timezone
from typing import Optional

import ccxt

from config.settings import settings
from .base import BrokerBase, OHLCV, Quote, Position, AccountInfo

_TIMEFRAME_MAP = {
    "1m": "1m", "5m": "5m", "15m": "15m",
    "1h": "1h", "4h": "4h", "1d": "1d",
}


class CryptoBroker(BrokerBase):
    """Crypto broker via ccxt (Binance). Supports testnet and live."""

    def __init__(self):
        options = {"defaultType": "spot"}
        if settings.binance_testnet:
            options["test"] = True

        self._exchange = ccxt.binance({
            "apiKey": settings.binance_api_key,
            "secret": settings.binance_secret_key,
            "options": options,
            "enableRateLimit": True,
        })
        if settings.binance_testnet:
            self._exchange.set_sandbox_mode(True)

    def get_account(self) -> AccountInfo:
        balance = self._exchange.fetch_balance()
        usdt = balance.get("USDT", {})
        free = float(usdt.get("free", 0))
        total = float(usdt.get("total", 0))
        return AccountInfo(cash=free, equity=total, buying_power=free, currency="USDT")

    def get_quote(self, symbol: str) -> Quote:
        ticker = self._exchange.fetch_ticker(symbol)
        bid = float(ticker["bid"] or ticker["last"])
        ask = float(ticker["ask"] or ticker["last"])
        return Quote(
            symbol=symbol,
            bid=bid,
            ask=ask,
            mid=(bid + ask) / 2,
            timestamp=datetime.fromtimestamp(ticker["timestamp"] / 1000, tz=timezone.utc),
        )

    def get_ohlcv(self, symbol: str, timeframe: str = "1d", limit: int = 100) -> list[OHLCV]:
        tf = _TIMEFRAME_MAP.get(timeframe, "1d")
        raw = self._exchange.fetch_ohlcv(symbol, timeframe=tf, limit=limit)
        return [
            OHLCV(
                timestamp=datetime.fromtimestamp(row[0] / 1000, tz=timezone.utc),
                open=row[1], high=row[2], low=row[3], close=row[4], volume=row[5],
            )
            for row in raw
        ]

    def get_positions(self) -> list[Position]:
        balance = self._exchange.fetch_balance()
        positions = []
        for asset, data in balance.items():
            if asset in ("info", "free", "used", "total") or not isinstance(data, dict):
                continue
            total = float(data.get("total", 0))
            if total <= 0:
                continue
            symbol = f"{asset}/USDT"
            try:
                ticker = self._exchange.fetch_ticker(symbol)
                price = float(ticker["last"])
                positions.append(Position(
                    symbol=symbol,
                    quantity=total,
                    avg_entry_price=0.0,  # ccxt spot doesn't track avg entry natively
                    current_price=price,
                    unrealized_pnl=0.0,
                    side="long",
                ))
            except Exception:
                pass
        return positions

    def place_order(
        self,
        symbol: str,
        side: str,
        quantity: float,
        order_type: str = "market",
        limit_price: Optional[float] = None,
        stop_loss: Optional[float] = None,
        take_profit: Optional[float] = None,
    ) -> str:
        price = limit_price if order_type == "limit" else None
        order = self._exchange.create_order(
            symbol=symbol,
            type=order_type,
            side=side,
            amount=quantity,
            price=price,
        )
        return str(order["id"])

    def cancel_order(self, order_id: str) -> bool:
        self._exchange.cancel_order(order_id)
        return True

    def get_order_status(self, order_id: str) -> dict:
        order = self._exchange.fetch_order(order_id)
        return {
            "id": str(order["id"]),
            "status": order["status"],
            "filled_qty": float(order.get("filled", 0)),
            "filled_avg_price": float(order.get("average", 0) or 0),
        }
