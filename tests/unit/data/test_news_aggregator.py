from datetime import datetime, timezone
from unittest.mock import patch, MagicMock

import pytest

from ahabs.data.news.aggregator import (
    aggregate_news_sentiment, fetch_news, NewsArticle, _score,
)


class TestSentimentScoring:
    def test_positive_headline_positive_score(self):
        score = _score("Stock surges to all-time high on record earnings beat")
        assert score > 0

    def test_negative_headline_negative_score(self):
        score = _score("Market crashes as recession fears grip investors")
        assert score < 0

    def test_neutral_headline_near_zero(self):
        score = _score("Company releases quarterly report")
        assert -0.3 < score < 0.3

    def test_score_in_range(self):
        for text in ["great rally", "terrible crash", "unchanged"]:
            s = _score(text)
            assert -1.0 <= s <= 1.0


class TestAggregateNewsSentiment:
    def test_empty_list_returns_zero(self):
        assert aggregate_news_sentiment([]) == 0.0

    def test_single_article_returns_its_score(self):
        articles = [NewsArticle("Test", "src", "url", None, 0.6)]
        assert aggregate_news_sentiment(articles) == pytest.approx(0.6)

    def test_average_of_mixed_scores(self):
        articles = [
            NewsArticle("a", "s", "u", None, 1.0),
            NewsArticle("b", "s", "u", None, -1.0),
        ]
        assert aggregate_news_sentiment(articles) == pytest.approx(0.0)

    def test_all_positive_stays_positive(self):
        articles = [NewsArticle("a", "s", "u", None, 0.5) for _ in range(5)]
        assert aggregate_news_sentiment(articles) > 0


class TestFetchNews:
    def test_returns_list(self):
        with patch("ahabs.data.news.aggregator.settings") as mock_settings:
            mock_settings.newsapi_key = ""  # no API key → skips NewsAPI
            result = fetch_news("Apple AAPL", ["AAPL"])
            assert isinstance(result, list)

    def test_newsapi_failure_returns_empty(self):
        with patch("ahabs.data.news.aggregator.settings") as mock_settings:
            mock_settings.newsapi_key = "fake_key"
            with patch("ahabs.data.news.aggregator.NewsApiClient") as mock_cls:
                mock_cls.return_value.get_everything.side_effect = Exception("API error")
                result = fetch_news("Apple", ["AAPL"])
                assert result == []

    def test_newsapi_articles_parsed_correctly(self):
        fake_response = {
            "articles": [
                {
                    "title": "Apple stock rockets higher",
                    "description": "Strong earnings beat",
                    "source": {"name": "Reuters"},
                    "url": "https://example.com/1",
                    "publishedAt": "2024-06-01T12:00:00Z",
                }
            ]
        }
        with patch("ahabs.data.news.aggregator.settings") as mock_settings:
            mock_settings.newsapi_key = "fake_key"
            with patch("ahabs.data.news.aggregator.NewsApiClient") as mock_cls:
                mock_cls.return_value.get_everything.return_value = fake_response
                result = fetch_news("Apple", ["AAPL"])
                assert len(result) == 1
                assert result[0].headline == "Apple stock rockets higher"
                assert result[0].source == "Reuters"
                assert result[0].sentiment_score is not None

    def test_results_sorted_newest_first(self):
        fake_response = {
            "articles": [
                {"title": "Older", "description": "", "source": {"name": "x"},
                 "url": "u", "publishedAt": "2024-01-01T00:00:00Z"},
                {"title": "Newer", "description": "", "source": {"name": "x"},
                 "url": "u", "publishedAt": "2024-06-01T00:00:00Z"},
            ]
        }
        with patch("ahabs.data.news.aggregator.settings") as mock_settings:
            mock_settings.newsapi_key = "fake_key"
            with patch("ahabs.data.news.aggregator.NewsApiClient") as mock_cls:
                mock_cls.return_value.get_everything.return_value = fake_response
                result = fetch_news("test", ["X"])
                assert result[0].headline == "Newer"
