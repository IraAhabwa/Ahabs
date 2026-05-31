import pytest

from ahabs.analysis.technical import analyse, _composite_score, TechnicalSignal
from tests.conftest import make_candles


class TestCompositeScore:
    def test_all_bullish_signals_give_positive_score(self):
        score = _composite_score(25, "bullish_cross", "oversold", "bullish", 0.05)
        assert score > 0.5

    def test_all_bearish_signals_give_negative_score(self):
        score = _composite_score(75, "bearish_cross", "overbought", "bearish", -0.05)
        assert score < -0.5

    def test_neutral_signals_give_near_zero(self):
        score = _composite_score(50, "neutral", "mid", "mixed", 0.0)
        assert abs(score) < 0.15

    def test_score_clamped_to_minus_one(self):
        score = _composite_score(80, "bearish_cross", "overbought", "bearish", -0.1)
        assert score >= -1.0

    def test_score_clamped_to_plus_one(self):
        score = _composite_score(20, "bullish_cross", "oversold", "bullish", 0.1)
        assert score <= 1.0

    def test_macd_bullish_cross_outweighs_neutral(self):
        score_cross = _composite_score(50, "bullish_cross", "mid", "mixed", 0.0)
        score_neutral = _composite_score(50, "neutral", "mid", "mixed", 0.0)
        assert score_cross > score_neutral

    def test_rsi_oversold_is_bullish_contribution(self):
        score_oversold = _composite_score(25, "neutral", "mid", "mixed", 0.0)
        score_overbought = _composite_score(75, "neutral", "mid", "mixed", 0.0)
        assert score_oversold > score_overbought


class TestAnalyse:
    def test_returns_technical_signal(self, bullish_candles):
        result = analyse("AAPL", bullish_candles)
        assert isinstance(result, TechnicalSignal)

    def test_symbol_passed_through(self, bullish_candles):
        result = analyse("TSLA", bullish_candles)
        assert result.symbol == "TSLA"

    def test_rsi_in_valid_range(self, bullish_candles):
        result = analyse("X", bullish_candles)
        assert 0 <= result.rsi <= 100

    def test_score_in_valid_range(self, bullish_candles):
        result = analyse("X", bullish_candles)
        assert -1.0 <= result.score <= 1.0

    def test_bullish_candles_positive_score(self, bullish_candles):
        result = analyse("X", bullish_candles)
        assert result.score > 0

    def test_bearish_candles_negative_score(self, bearish_candles):
        result = analyse("X", bearish_candles)
        assert result.score < 0

    def test_trend_field_valid(self, bullish_candles):
        result = analyse("X", bullish_candles)
        assert result.trend in ("bullish", "bearish", "neutral")

    def test_macd_signal_valid(self, bullish_candles):
        result = analyse("X", bullish_candles)
        assert result.macd_signal in ("bullish_cross", "bearish_cross", "bullish", "bearish", "neutral")

    def test_bb_position_valid(self, flat_candles):
        result = analyse("X", flat_candles)
        assert result.bb_position in ("oversold", "overbought", "mid")

    def test_support_below_resistance(self, bullish_candles):
        result = analyse("X", bullish_candles)
        assert result.support <= result.resistance

    def test_atr_positive(self, bullish_candles):
        result = analyse("X", bullish_candles)
        assert result.atr > 0

    def test_details_dict_has_expected_keys(self, bullish_candles):
        result = analyse("X", bullish_candles)
        for key in ("ema20", "ema50", "bb_upper", "bb_lower", "macd", "signal_line"):
            assert key in result.details

    def test_raises_with_too_few_candles(self):
        tiny = make_candles(10)
        with pytest.raises(ValueError, match="at least 30"):
            analyse("X", tiny)

    def test_exactly_30_candles_ok(self):
        candles = make_candles(30)
        result = analyse("X", candles)
        assert isinstance(result, TechnicalSignal)
