"""
Telegram bot for human-in-the-loop trade approval.

Flow:
  Bot sends a trade proposal message with ✅ Approve / ❌ Reject inline buttons.
  User taps a button → callback handler approves/rejects the order in the paper engine.
"""
import asyncio
from typing import TYPE_CHECKING

import structlog
from telegram import Update, InlineKeyboardButton, InlineKeyboardMarkup
from telegram.ext import (
    Application, CallbackQueryHandler, CommandHandler, ContextTypes,
)

from config.settings import settings

if TYPE_CHECKING:
    from ahabs.trading.paper_engine import PaperTradingEngine

log = structlog.get_logger()

_APPROVE_PREFIX = "approve:"
_REJECT_PREFIX = "reject:"


class TelegramApprovalBot:
    def __init__(self, engine: "PaperTradingEngine"):
        self._engine = engine
        self._app = (
            Application.builder()
            .token(settings.telegram_bot_token)
            .build()
        )
        self._app.add_handler(CommandHandler("status", self._handle_status))
        self._app.add_handler(CommandHandler("portfolio", self._handle_portfolio))
        self._app.add_handler(CallbackQueryHandler(self._handle_callback))

    async def send_trade_proposal(
        self,
        order_id: int,
        symbol: str,
        market: str,
        direction: str,
        strategy: str,
        confidence: float,
        entry: float,
        stop_loss: float,
        take_profit: float,
        risk_reward: float,
        quantity: float,
        position_value: float,
        rationale: str,
    ) -> None:
        direction_emoji = "📈" if direction == "long" else "📉"
        text = (
            f"{direction_emoji} *Trade Proposal #{order_id}*\n\n"
            f"*Symbol:* `{symbol}` ({market.upper()})\n"
            f"*Direction:* {direction.upper()}\n"
            f"*Strategy:* {strategy}\n"
            f"*Confidence:* {confidence:.0%}\n\n"
            f"*Entry:* `{entry:.5f}`\n"
            f"*Stop Loss:* `{stop_loss:.5f}`\n"
            f"*Take Profit:* `{take_profit:.5f}`\n"
            f"*Risk/Reward:* `{risk_reward:.2f}`\n\n"
            f"*Quantity:* `{quantity}`\n"
            f"*Position Value:* `${position_value:,.2f}`\n\n"
            f"*AI Rationale:*\n_{rationale}_"
        )
        keyboard = InlineKeyboardMarkup([
            [
                InlineKeyboardButton("✅ Approve", callback_data=f"{_APPROVE_PREFIX}{order_id}"),
                InlineKeyboardButton("❌ Reject", callback_data=f"{_REJECT_PREFIX}{order_id}"),
            ]
        ])
        await self._app.bot.send_message(
            chat_id=settings.telegram_chat_id,
            text=text,
            parse_mode="Markdown",
            reply_markup=keyboard,
        )

    async def _handle_callback(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        query = update.callback_query
        await query.answer()
        data = query.data or ""

        if data.startswith(_APPROVE_PREFIX):
            order_id = int(data[len(_APPROVE_PREFIX):])
            # We need a current price — fetch from the order for now; engine will use entry price
            with self._engine._Session() as session:
                from ahabs.db.models import Order
                order = session.get(Order, order_id)
                price = order.entry_price if order else 0.0
            success = self._engine.approve_order(order_id, current_price=price, approved_by="telegram")
            msg = f"✅ Order #{order_id} *approved* and filled." if success else f"⚠️ Could not fill order #{order_id}."
        elif data.startswith(_REJECT_PREFIX):
            order_id = int(data[len(_REJECT_PREFIX):])
            self._engine.reject_order(order_id, reason="Rejected via Telegram")
            msg = f"❌ Order #{order_id} *rejected*."
        else:
            msg = "Unknown action."

        await query.edit_message_text(text=msg, parse_mode="Markdown")

    async def _handle_status(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        pending = self._engine.get_pending_orders()
        if not pending:
            text = "No pending orders."
        else:
            lines = [f"*Pending Orders ({len(pending)}):*"]
            for o in pending:
                lines.append(f"  • #{o.id} {o.symbol} {o.side.value.upper()} {o.quantity}")
            text = "\n".join(lines)
        await update.message.reply_text(text, parse_mode="Markdown")

    async def _handle_portfolio(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        p = self._engine.get_portfolio()
        text = (
            f"*Portfolio Summary*\n\n"
            f"Cash: `${p['cash']:,.2f}`\n"
            f"Equity: `${p['equity']:,.2f}`\n"
            f"Open Positions Value: `${p['open_positions_value']:,.2f}`\n"
            f"Total P&L: `${p['total_pnl']:+,.2f}`\n"
        )
        await update.message.reply_text(text, parse_mode="Markdown")

    def run(self):
        """Start the bot (blocking)."""
        log.info("telegram_bot_starting")
        self._app.run_polling()
