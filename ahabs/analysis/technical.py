from dataclasses import dataclass

import numpy as np
import pandas as pd
import ta

from ahabs.brokers.base import OHLCV


@dataclass
class TechnicalSignal:
    symbol: str
    score: float          # -1.0 (strong sell) to +1.0 (strong buy)
    trend: str            # "bullish" | "bearish" | "neutral"
    rsi: float
    macd_signal: str      # "bullish_cross" | "bearish_cross" | "neutral"
    bb_position: str      # "oversold" | "overbought" | "mid"
    ema_alignment: str    # "bullish" | "bearish" | "mixed"
    support: float
    resistance: float
    atr: float            # average true range (volatility proxy)
    details: dict


def analyse(symbol: str, candles: list[OHLCV]) -> TechnicalSignal:
    """Run a suite of technical indicators and return a composite signal."""
    if len(candles) < 30:
        raise ValueError(f"Need at least 30 candles for technical analysis, got {len(candles)}")

    df = pd.DataFrame([{
        "open": c.open, "high": c.high, "low": c.low,
        "close": c.close, "volume": c.volume,
    } for c in candles])

    close = df["close"]
    high = df["high"]
    low = df["low"]

    # RSI
    rsi_series = ta.momentum.RSIIndicator(close=close, window=14).rsi()
    rsi = float(rsi_series.iloc[-1])

    # MACD
    macd_ind = ta.trend.MACD(close=close)
    macd_line = macd_ind.macd().iloc[-1]
    signal_line = macd_ind.macd_signal().iloc[-1]
    macd_prev = macd_ind.macd().iloc[-2]
    sig_prev = macd_ind.macd_signal().iloc[-2]
    if macd_prev < sig_prev and macd_line > signal_line:
        macd_signal = "bullish_cross"
    elif macd_prev > sig_prev and macd_line < signal_line:
        macd_signal = "bearish_cross"
    else:
        macd_signal = "bullish" if macd_line > signal_line else "bearish"

    # Bollinger Bands
    bb = ta.volatility.BollingerBands(close=close, window=20, window_dev=2)
    bb_upper = float(bb.bollinger_hband().iloc[-1])
    bb_lower = float(bb.bollinger_lband().iloc[-1])
    current_price = float(close.iloc[-1])
    if current_price <= bb_lower:
        bb_position = "oversold"
    elif current_price >= bb_upper:
        bb_position = "overbought"
    else:
        bb_position = "mid"

    # EMA alignment (20, 50, 200)
    ema20 = float(ta.trend.EMAIndicator(close=close, window=20).ema_indicator().iloc[-1])
    ema50 = float(ta.trend.EMAIndicator(close=close, window=50).ema_indicator().iloc[-1])
    ema200 = float(ta.trend.EMAIndicator(close=close, window=200).ema_indicator().iloc[-1]) if len(df) >= 200 else ema50
    if ema20 > ema50 > ema200:
        ema_alignment = "bullish"
    elif ema20 < ema50 < ema200:
        ema_alignment = "bearish"
    else:
        ema_alignment = "mixed"

    # ATR
    atr = float(ta.volatility.AverageTrueRange(high=high, low=low, close=close, window=14).average_true_range().iloc[-1])

    # Support & resistance (simple swing high/low over last 20 bars)
    recent = df.tail(20)
    support = float(recent["low"].min())
    resistance = float(recent["high"].max())

    # Trend via 50-bar slope
    slope = (float(close.iloc[-1]) - float(close.iloc[-50])) / float(close.iloc[-50]) if len(df) >= 50 else 0
    trend = "bullish" if slope > 0.02 else ("bearish" if slope < -0.02 else "neutral")

    # Composite score: weighted combination of signals
    score = _composite_score(rsi, macd_signal, bb_position, ema_alignment, slope)

    return TechnicalSignal(
        symbol=symbol,
        score=score,
        trend=trend,
        rsi=rsi,
        macd_signal=macd_signal,
        bb_position=bb_position,
        ema_alignment=ema_alignment,
        support=support,
        resistance=resistance,
        atr=atr,
        details={
            "ema20": ema20, "ema50": ema50, "ema200": ema200,
            "bb_upper": bb_upper, "bb_lower": bb_lower,
            "macd": macd_line, "signal_line": signal_line,
            "price_slope_50": slope,
        },
    )


def _composite_score(
    rsi: float,
    macd_signal: str,
    bb_position: str,
    ema_alignment: str,
    slope: float,
) -> float:
    score = 0.0

    # RSI contribution (weight 0.25)
    if rsi < 30:
        score += 0.25
    elif rsi > 70:
        score -= 0.25
    else:
        score += 0.25 * (50 - rsi) / 50

    # MACD contribution (weight 0.25)
    macd_map = {
        "bullish_cross": 0.25, "bullish": 0.10,
        "bearish_cross": -0.25, "bearish": -0.10,
        "neutral": 0.0,
    }
    score += macd_map.get(macd_signal, 0.0)

    # Bollinger Band contribution (weight 0.20)
    bb_map = {"oversold": 0.20, "overbought": -0.20, "mid": 0.0}
    score += bb_map.get(bb_position, 0.0)

    # EMA alignment contribution (weight 0.20)
    ema_map = {"bullish": 0.20, "bearish": -0.20, "mixed": 0.0}
    score += ema_map.get(ema_alignment, 0.0)

    # Trend slope contribution (weight 0.10)
    score += max(min(slope * 5, 0.10), -0.10)

    return max(min(score, 1.0), -1.0)
