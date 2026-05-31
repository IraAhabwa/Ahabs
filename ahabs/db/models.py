from datetime import datetime
from enum import Enum as PyEnum

from sqlalchemy import (
    Boolean, Column, DateTime, Enum, Float, Integer, String, Text, JSON,
    ForeignKey, create_engine,
)
from sqlalchemy.orm import DeclarativeBase, relationship, sessionmaker

from config.settings import settings


class Base(DeclarativeBase):
    pass


class MarketType(str, PyEnum):
    CRYPTO = "crypto"
    STOCK = "stock"
    FOREX = "forex"
    OPTIONS = "options"


class OrderSide(str, PyEnum):
    BUY = "buy"
    SELL = "sell"


class OrderStatus(str, PyEnum):
    PENDING_APPROVAL = "pending_approval"
    APPROVED = "approved"
    REJECTED = "rejected"
    SUBMITTED = "submitted"
    FILLED = "filled"
    CANCELLED = "cancelled"
    FAILED = "failed"


class SignalDirection(str, PyEnum):
    LONG = "long"
    SHORT = "short"
    NEUTRAL = "neutral"


class Signal(Base):
    __tablename__ = "signals"

    id = Column(Integer, primary_key=True, autoincrement=True)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)

    symbol = Column(String(32), nullable=False)
    market = Column(Enum(MarketType), nullable=False)
    direction = Column(Enum(SignalDirection), nullable=False)
    confidence = Column(Float, nullable=False)
    strategy = Column(String(64), nullable=False)

    # Raw inputs used to generate the signal
    technical_score = Column(Float)
    sentiment_score = Column(Float)
    news_score = Column(Float)

    # AI reasoning
    ai_rationale = Column(Text)
    ai_suggested_entry = Column(Float)
    ai_suggested_stop = Column(Float)
    ai_suggested_target = Column(Float)
    ai_risk_reward_ratio = Column(Float)

    raw_data = Column(JSON)

    orders = relationship("Order", back_populates="signal")


class Order(Base):
    __tablename__ = "orders"

    id = Column(Integer, primary_key=True, autoincrement=True)
    signal_id = Column(Integer, ForeignKey("signals.id"), nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

    symbol = Column(String(32), nullable=False)
    market = Column(Enum(MarketType), nullable=False)
    side = Column(Enum(OrderSide), nullable=False)
    quantity = Column(Float, nullable=False)
    entry_price = Column(Float)
    stop_loss = Column(Float)
    take_profit = Column(Float)

    status = Column(Enum(OrderStatus), default=OrderStatus.PENDING_APPROVAL, nullable=False)
    broker_order_id = Column(String(128))

    # Paper trading fill details
    fill_price = Column(Float)
    fill_time = Column(DateTime)
    pnl = Column(Float)

    # Approval tracking
    telegram_message_id = Column(Integer)
    approved_by = Column(String(64))
    rejection_reason = Column(Text)

    signal = relationship("Signal", back_populates="orders")


class Portfolio(Base):
    __tablename__ = "portfolio_snapshots"

    id = Column(Integer, primary_key=True, autoincrement=True)
    recorded_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    cash = Column(Float, nullable=False)
    equity = Column(Float, nullable=False)
    open_positions_value = Column(Float, nullable=False)
    daily_pnl = Column(Float, default=0.0)
    total_pnl = Column(Float, default=0.0)
    positions = Column(JSON)


class NewsItem(Base):
    __tablename__ = "news_items"

    id = Column(Integer, primary_key=True, autoincrement=True)
    fetched_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    published_at = Column(DateTime)
    source = Column(String(64))
    headline = Column(Text, nullable=False)
    url = Column(String(512))
    sentiment_score = Column(Float)
    related_symbols = Column(JSON)


def get_engine():
    return create_engine(settings.database_url, connect_args={"check_same_thread": False})


def get_session_factory():
    engine = get_engine()
    Base.metadata.create_all(engine)
    return sessionmaker(bind=engine)
