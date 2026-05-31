from datetime import datetime
from typing import Optional

from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest, StockLatestQuoteRequest
from alpaca.data.timeframe import TimeFrame, TimeFrameUnit
from alpaca.trading.client import TradingClient
from alpaca.trading.enums import OrderSide, OrderType, TimeInForce
from alpaca.trading.requests import MarketOrderRequest, LimitOrderRequest, TakeProfitRequest, StopLossRequest

from config.settings import settings
from .base import BrokerBase, OHLCV, Quote, Position, AccountInfo

_TIMEFRAME_MAP = {
    "1m": TimeFrame(1, TimeFrameUnit.Minute),
    "5m": TimeFrame(5, TimeFrameUnit.Minute),
    "15m": TimeFrame(15, TimeFrameUnit.Minute),
    "1h": TimeFrame(1, TimeFrameUnit.Hour),
    "4h": TimeFrame(4, TimeFrameUnit.Hour),
    "1d": TimeFrame(1, TimeFrameUnit.Day),
}


class AlpacaBroker(BrokerBase):
    """Alpaca broker for US stocks and options. Supports paper and live trading."""

    def __init__(self):
        self._trading = TradingClient(
            api_key=settings.alpaca_api_key,
            secret_key=settings.alpaca_secret_key,
            paper=settings.alpaca_base_url.startswith("https://paper"),
        )
        self._data = StockHistoricalDataClient(
            api_key=settings.alpaca_api_key,
            secret_key=settings.alpaca_secret_key,
        )

    def get_account(self) -> AccountInfo:
        acct = self._trading.get_account()
        return AccountInfo(
            cash=float(acct.cash),
            equity=float(acct.equity),
            buying_power=float(acct.buying_power),
            currency="USD",
        )

    def get_quote(self, symbol: str) -> Quote:
        req = StockLatestQuoteRequest(symbol_or_symbols=symbol)
        data = self._data.get_stock_latest_quote(req)
        q = data[symbol]
        mid = (float(q.bid_price) + float(q.ask_price)) / 2
        return Quote(
            symbol=symbol,
            bid=float(q.bid_price),
            ask=float(q.ask_price),
            mid=mid,
            timestamp=q.timestamp,
        )

    def get_ohlcv(self, symbol: str, timeframe: str = "1d", limit: int = 100) -> list[OHLCV]:
        tf = _TIMEFRAME_MAP.get(timeframe, TimeFrame(1, TimeFrameUnit.Day))
        req = StockBarsRequest(symbol_or_symbols=symbol, timeframe=tf, limit=limit)
        bars = self._data.get_stock_bars(req)
        return [
            OHLCV(
                timestamp=b.timestamp,
                open=float(b.open),
                high=float(b.high),
                low=float(b.low),
                close=float(b.close),
                volume=float(b.volume),
            )
            for b in bars[symbol]
        ]

    def get_positions(self) -> list[Position]:
        positions = self._trading.get_all_positions()
        return [
            Position(
                symbol=p.symbol,
                quantity=float(p.qty),
                avg_entry_price=float(p.avg_entry_price),
                current_price=float(p.current_price),
                unrealized_pnl=float(p.unrealized_pl),
                side="long" if float(p.qty) > 0 else "short",
            )
            for p in positions
        ]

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
        alpaca_side = OrderSide.BUY if side == "buy" else OrderSide.SELL
        tp_req = TakeProfitRequest(limit_price=take_profit) if take_profit else None
        sl_req = StopLossRequest(stop_price=stop_loss) if stop_loss else None

        if order_type == "limit" and limit_price:
            req = LimitOrderRequest(
                symbol=symbol,
                qty=quantity,
                side=alpaca_side,
                time_in_force=TimeInForce.DAY,
                limit_price=limit_price,
                take_profit=tp_req,
                stop_loss=sl_req,
            )
        else:
            req = MarketOrderRequest(
                symbol=symbol,
                qty=quantity,
                side=alpaca_side,
                time_in_force=TimeInForce.DAY,
                take_profit=tp_req,
                stop_loss=sl_req,
            )

        order = self._trading.submit_order(req)
        return str(order.id)

    def cancel_order(self, order_id: str) -> bool:
        self._trading.cancel_order_by_id(order_id)
        return True

    def get_order_status(self, order_id: str) -> dict:
        order = self._trading.get_order_by_id(order_id)
        return {
            "id": str(order.id),
            "status": order.status.value,
            "filled_qty": float(order.filled_qty or 0),
            "filled_avg_price": float(order.filled_avg_price or 0),
        }
