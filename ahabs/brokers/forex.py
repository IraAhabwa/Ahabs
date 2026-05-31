from datetime import datetime, timezone
from typing import Optional

import oandapyV20
import oandapyV20.endpoints.accounts as accounts_ep
import oandapyV20.endpoints.orders as orders_ep
import oandapyV20.endpoints.positions as positions_ep
import oandapyV20.endpoints.pricing as pricing_ep
import oandapyV20.endpoints.instruments as instruments_ep

from config.settings import settings
from .base import BrokerBase, OHLCV, Quote, Position, AccountInfo

_OANDA_GRANULARITY = {
    "1m": "M1", "5m": "M5", "15m": "M15",
    "1h": "H1", "4h": "H4", "1d": "D",
}


class ForexBroker(BrokerBase):
    """Forex broker via OANDA. Supports practice and live accounts."""

    def __init__(self):
        env = settings.oanda_environment.value
        self._client = oandapyV20.API(
            access_token=settings.oanda_api_key,
            environment=env,
        )
        self._account_id = settings.oanda_account_id

    def get_account(self) -> AccountInfo:
        req = accounts_ep.AccountDetails(self._account_id)
        resp = self._client.request(req)
        acct = resp["account"]
        return AccountInfo(
            cash=float(acct["balance"]),
            equity=float(acct["NAV"]),
            buying_power=float(acct["marginAvailable"]),
            currency=acct["currency"],
        )

    def get_quote(self, symbol: str) -> Quote:
        # OANDA uses underscore: EUR_USD instead of EUR/USD
        instrument = symbol.replace("/", "_")
        req = pricing_ep.PricingInfo(self._account_id, params={"instruments": instrument})
        resp = self._client.request(req)
        price = resp["prices"][0]
        bid = float(price["bids"][0]["price"])
        ask = float(price["asks"][0]["price"])
        return Quote(
            symbol=symbol,
            bid=bid,
            ask=ask,
            mid=(bid + ask) / 2,
            timestamp=datetime.now(tz=timezone.utc),
        )

    def get_ohlcv(self, symbol: str, timeframe: str = "1d", limit: int = 100) -> list[OHLCV]:
        instrument = symbol.replace("/", "_")
        gran = _OANDA_GRANULARITY.get(timeframe, "D")
        req = instruments_ep.InstrumentsCandles(
            instrument,
            params={"count": limit, "granularity": gran, "price": "M"},
        )
        resp = self._client.request(req)
        result = []
        for candle in resp["candles"]:
            if not candle.get("complete", True):
                continue
            mid = candle["mid"]
            result.append(OHLCV(
                timestamp=datetime.fromisoformat(candle["time"].replace("Z", "+00:00")),
                open=float(mid["o"]),
                high=float(mid["h"]),
                low=float(mid["l"]),
                close=float(mid["c"]),
                volume=float(candle.get("volume", 0)),
            ))
        return result

    def get_positions(self) -> list[Position]:
        req = positions_ep.OpenPositions(self._account_id)
        resp = self._client.request(req)
        result = []
        for pos in resp["positions"]:
            long_units = float(pos["long"]["units"])
            short_units = float(pos["short"]["units"])
            if long_units != 0:
                result.append(Position(
                    symbol=pos["instrument"].replace("_", "/"),
                    quantity=long_units,
                    avg_entry_price=float(pos["long"]["averagePrice"]),
                    current_price=0.0,
                    unrealized_pnl=float(pos["long"]["unrealizedPL"]),
                    side="long",
                ))
            if short_units != 0:
                result.append(Position(
                    symbol=pos["instrument"].replace("_", "/"),
                    quantity=abs(short_units),
                    avg_entry_price=float(pos["short"]["averagePrice"]),
                    current_price=0.0,
                    unrealized_pnl=float(pos["short"]["unrealizedPL"]),
                    side="short",
                ))
        return result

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
        instrument = symbol.replace("/", "_")
        units = quantity if side == "buy" else -quantity
        order_data: dict = {
            "order": {
                "instrument": instrument,
                "units": str(int(units)),
                "timeInForce": "FOK",
                "type": "MARKET" if order_type == "market" else "LIMIT",
            }
        }
        if order_type == "limit" and limit_price:
            order_data["order"]["price"] = str(limit_price)
        if stop_loss:
            order_data["order"]["stopLossOnFill"] = {"price": str(stop_loss)}
        if take_profit:
            order_data["order"]["takeProfitOnFill"] = {"price": str(take_profit)}

        req = orders_ep.OrderCreate(self._account_id, data=order_data)
        resp = self._client.request(req)
        return resp.get("orderFillTransaction", {}).get("id", "")

    def cancel_order(self, order_id: str) -> bool:
        req = orders_ep.OrderCancel(self._account_id, order_id)
        self._client.request(req)
        return True

    def get_order_status(self, order_id: str) -> dict:
        req = orders_ep.OrderDetails(self._account_id, order_id)
        resp = self._client.request(req)
        order = resp["order"]
        return {
            "id": order["id"],
            "status": order["state"],
            "filled_qty": 0.0,
            "filled_avg_price": 0.0,
        }
