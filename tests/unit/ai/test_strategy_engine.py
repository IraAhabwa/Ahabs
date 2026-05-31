import json
from unittest.mock import MagicMock, patch

import pytest

from ahabs.ai.strategy_engine import build_recommendation, _neutral_recommendation, StrategyRecommendation
from ahabs.analysis.technical import TechnicalSignal
from ahabs.db.models import MarketType, SignalDirection


def _make_technical(score: float = 0.5) -> TechnicalSignal:
    return TechnicalSignal(
        symbol="AAPL",
        score=score,
        trend="bullish",
        rsi=45.0,
        macd_signal="bullish",
        bb_position="mid",
        ema_alignment="bullish",
        support=148.0,
        resistance=155.0,
        atr=1.5,
        details={},
    )


def _mock_ai_response(direction="long", strategy="momentum", confidence=0.80) -> MagicMock:
    payload = {
        "direction": direction,
        "strategy": strategy,
        "confidence": confidence,
        "entry_price": 150.0,
        "stop_loss": 145.0,
        "take_profit": 165.0,
        "risk_reward_ratio": 3.0,
        "rationale": "Strong uptrend with bullish confluence.",
    }
    content = MagicMock()
    content.text = json.dumps(payload)
    response = MagicMock()
    response.content = [content]
    return response


class TestNeutralRecommendation:
    def test_direction_is_neutral(self):
        rec = _neutral_recommendation(0.0, 0.0, 0.0)
        assert rec.direction == SignalDirection.NEUTRAL

    def test_confidence_is_zero(self):
        rec = _neutral_recommendation(0.0, 0.0, 0.0)
        assert rec.confidence == 0.0

    def test_scores_preserved(self):
        rec = _neutral_recommendation(0.5, -0.2, 0.3)
        assert rec.technical_score == pytest.approx(0.5)
        assert rec.sentiment_score == pytest.approx(-0.2)
        assert rec.news_score == pytest.approx(0.3)


class TestBuildRecommendation:
    @patch("ahabs.ai.strategy_engine.anthropic.Anthropic")
    def test_long_recommendation_returned(self, mock_anthropic):
        mock_anthropic.return_value.messages.create.return_value = _mock_ai_response("long")
        rec = build_recommendation(
            "AAPL", MarketType.STOCK, 150.0, _make_technical(),
            [], 0.3, 0.2, 90_000, 2,
        )
        assert rec.direction == SignalDirection.LONG

    @patch("ahabs.ai.strategy_engine.anthropic.Anthropic")
    def test_short_recommendation_returned(self, mock_anthropic):
        mock_anthropic.return_value.messages.create.return_value = _mock_ai_response("short")
        rec = build_recommendation(
            "AAPL", MarketType.STOCK, 150.0, _make_technical(-0.6),
            [], -0.4, -0.3, 90_000, 2,
        )
        assert rec.direction == SignalDirection.SHORT

    @patch("ahabs.ai.strategy_engine.anthropic.Anthropic")
    def test_neutral_when_ai_says_neutral(self, mock_anthropic):
        mock_anthropic.return_value.messages.create.return_value = _mock_ai_response("neutral", confidence=0.3)
        rec = build_recommendation(
            "AAPL", MarketType.STOCK, 150.0, _make_technical(),
            [], 0.0, 0.0, 90_000, 2,
        )
        assert rec.direction == SignalDirection.NEUTRAL

    @patch("ahabs.ai.strategy_engine.anthropic.Anthropic")
    def test_invalid_json_returns_neutral(self, mock_anthropic):
        bad = MagicMock()
        bad.text = "This is not JSON at all!!"
        resp = MagicMock()
        resp.content = [bad]
        mock_anthropic.return_value.messages.create.return_value = resp

        rec = build_recommendation(
            "AAPL", MarketType.STOCK, 150.0, _make_technical(),
            [], 0.0, 0.0, 90_000, 2,
        )
        assert rec.direction == SignalDirection.NEUTRAL

    @patch("ahabs.ai.strategy_engine.anthropic.Anthropic")
    def test_confidence_propagated(self, mock_anthropic):
        mock_anthropic.return_value.messages.create.return_value = _mock_ai_response(confidence=0.72)
        rec = build_recommendation(
            "AAPL", MarketType.STOCK, 150.0, _make_technical(),
            [], 0.0, 0.0, 90_000, 2,
        )
        assert rec.confidence == pytest.approx(0.72)

    @patch("ahabs.ai.strategy_engine.anthropic.Anthropic")
    def test_entry_stop_target_set(self, mock_anthropic):
        mock_anthropic.return_value.messages.create.return_value = _mock_ai_response()
        rec = build_recommendation(
            "AAPL", MarketType.STOCK, 150.0, _make_technical(),
            [], 0.0, 0.0, 90_000, 2,
        )
        assert rec.entry_price == pytest.approx(150.0)
        assert rec.stop_loss == pytest.approx(145.0)
        assert rec.take_profit == pytest.approx(165.0)

    @patch("ahabs.ai.strategy_engine.anthropic.Anthropic")
    def test_scores_are_passed_through(self, mock_anthropic):
        mock_anthropic.return_value.messages.create.return_value = _mock_ai_response()
        technical = _make_technical(score=0.75)
        rec = build_recommendation(
            "AAPL", MarketType.STOCK, 150.0, technical,
            [], 0.45, 0.20, 90_000, 2,
        )
        assert rec.technical_score == pytest.approx(0.75)
        assert rec.news_score == pytest.approx(0.45)
        assert rec.sentiment_score == pytest.approx(0.20)
