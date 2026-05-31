from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Optional

import structlog
from newsapi import NewsApiClient
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

from config.settings import settings

log = structlog.get_logger()
_vader = SentimentIntensityAnalyzer()


@dataclass
class NewsArticle:
    headline: str
    source: str
    url: str
    published_at: Optional[datetime]
    sentiment_score: float  # -1.0 (very negative) to +1.0 (very positive)
    related_symbols: list[str] = field(default_factory=list)


def _score(text: str) -> float:
    scores = _vader.polarity_scores(text)
    return scores["compound"]  # already in [-1, 1]


def fetch_news(query: str, symbols: list[str], lookback_hours: int = 24) -> list[NewsArticle]:
    """Fetch recent news articles relevant to the given query/symbols and score their sentiment."""
    articles: list[NewsArticle] = []

    if settings.newsapi_key:
        articles += _fetch_newsapi(query, symbols, lookback_hours)

    return sorted(articles, key=lambda a: a.published_at or datetime.min, reverse=True)


def _fetch_newsapi(query: str, symbols: list[str], lookback_hours: int) -> list[NewsArticle]:
    client = NewsApiClient(api_key=settings.newsapi_key)
    from_dt = (datetime.now(tz=timezone.utc) - timedelta(hours=lookback_hours)).strftime("%Y-%m-%dT%H:%M:%S")

    try:
        resp = client.get_everything(
            q=query,
            language="en",
            sort_by="publishedAt",
            from_param=from_dt,
            page_size=20,
        )
    except Exception as exc:
        log.warning("newsapi_fetch_failed", error=str(exc))
        return []

    results = []
    for art in resp.get("articles", []):
        headline = art.get("title") or art.get("description") or ""
        if not headline:
            continue
        score = _score(headline + " " + (art.get("description") or ""))
        pub = None
        if art.get("publishedAt"):
            try:
                pub = datetime.fromisoformat(art["publishedAt"].replace("Z", "+00:00"))
            except ValueError:
                pass
        results.append(NewsArticle(
            headline=headline,
            source=art.get("source", {}).get("name", ""),
            url=art.get("url", ""),
            published_at=pub,
            sentiment_score=score,
            related_symbols=symbols,
        ))
    return results


def aggregate_news_sentiment(articles: list[NewsArticle]) -> float:
    """Return the average sentiment score across articles. Returns 0.0 if no articles."""
    if not articles:
        return 0.0
    return sum(a.sentiment_score for a in articles) / len(articles)
