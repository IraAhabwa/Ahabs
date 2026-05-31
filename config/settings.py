from enum import Enum
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class TradingMode(str, Enum):
    PAPER = "paper"
    LIVE = "live"


class OandaEnvironment(str, Enum):
    PRACTICE = "practice"
    LIVE = "live"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # AI
    anthropic_api_key: str = Field(default="")

    # Alpaca
    alpaca_api_key: str = Field(default="")
    alpaca_secret_key: str = Field(default="")
    alpaca_base_url: str = Field(default="https://paper-api.alpaca.markets")

    # Crypto (Binance)
    binance_api_key: str = Field(default="")
    binance_secret_key: str = Field(default="")
    binance_testnet: bool = Field(default=True)

    # Forex (OANDA)
    oanda_api_key: str = Field(default="")
    oanda_account_id: str = Field(default="")
    oanda_environment: OandaEnvironment = Field(default=OandaEnvironment.PRACTICE)

    # News
    newsapi_key: str = Field(default="")
    finnhub_api_key: str = Field(default="")

    # Social Sentiment
    reddit_client_id: str = Field(default="")
    reddit_client_secret: str = Field(default="")
    reddit_user_agent: str = Field(default="ahabs-bot/1.0")
    twitter_bearer_token: str = Field(default="")

    # Telegram
    telegram_bot_token: str = Field(default="")
    telegram_chat_id: str = Field(default="")

    # Database
    database_url: str = Field(default="sqlite:///ahabs.db")

    # Trading
    trading_mode: TradingMode = Field(default=TradingMode.PAPER)

    # Risk parameters
    max_portfolio_risk_pct: float = Field(default=0.02)
    max_position_size_pct: float = Field(default=0.10)
    max_daily_loss_pct: float = Field(default=0.05)
    max_open_positions: int = Field(default=10)

    # Bot behaviour
    scan_interval_seconds: int = Field(default=300)
    min_signal_confidence: float = Field(default=0.65)


settings = Settings()
