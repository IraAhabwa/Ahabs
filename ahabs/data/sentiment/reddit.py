from dataclasses import dataclass

import structlog
import praw
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

from config.settings import settings

log = structlog.get_logger()
_vader = SentimentIntensityAnalyzer()

_SUBREDDITS_BY_MARKET = {
    "crypto": ["CryptoCurrency", "Bitcoin", "ethereum", "altcoin"],
    "stock": ["wallstreetbets", "stocks", "investing", "StockMarket"],
    "forex": ["Forex", "Daytrading"],
    "options": ["options", "wallstreetbets"],
}


@dataclass
class RedditPost:
    title: str
    score: int
    num_comments: int
    subreddit: str
    sentiment_score: float


def fetch_reddit_sentiment(symbols: list[str], market: str = "stock", limit: int = 50) -> float:
    """
    Scrape relevant subreddits for posts mentioning the symbols, score sentiment,
    and return a weighted average (weighted by Reddit post score).
    Returns 0.0 if Reddit is not configured or no posts are found.
    """
    if not settings.reddit_client_id or not settings.reddit_client_secret:
        log.debug("reddit_not_configured")
        return 0.0

    try:
        reddit = praw.Reddit(
            client_id=settings.reddit_client_id,
            client_secret=settings.reddit_client_secret,
            user_agent=settings.reddit_user_agent,
            ratelimit_seconds=5,
        )
    except Exception as exc:
        log.warning("reddit_init_failed", error=str(exc))
        return 0.0

    subreddits = _SUBREDDITS_BY_MARKET.get(market, _SUBREDDITS_BY_MARKET["stock"])
    posts: list[RedditPost] = []
    query = " OR ".join(symbols)

    for sub_name in subreddits:
        try:
            sub = reddit.subreddit(sub_name)
            for submission in sub.search(query, sort="new", time_filter="day", limit=limit):
                text = submission.title + " " + (submission.selftext or "")
                score = _vader.polarity_scores(text)["compound"]
                posts.append(RedditPost(
                    title=submission.title,
                    score=max(submission.score, 1),
                    num_comments=submission.num_comments,
                    subreddit=sub_name,
                    sentiment_score=score,
                ))
        except Exception as exc:
            log.warning("reddit_sub_failed", subreddit=sub_name, error=str(exc))

    if not posts:
        return 0.0

    total_weight = sum(p.score for p in posts)
    weighted_sum = sum(p.sentiment_score * p.score for p in posts)
    return weighted_sum / total_weight
