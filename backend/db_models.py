from __future__ import annotations

from datetime import datetime

from sqlalchemy import DateTime, Float, ForeignKey, Index, Integer, String, Text, func
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship

from .db import Base


class Search(Base):
    """One call to /analyze_topic."""

    __tablename__ = "searches"

    id: Mapped[int] = mapped_column(primary_key=True)
    keyword: Mapped[str] = mapped_column(String(200))
    keyword_norm: Mapped[str] = mapped_column(String(200), index=True)
    source: Mapped[str] = mapped_column(String(20))
    requested_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    item_count: Mapped[int] = mapped_column(Integer, default=0)
    new_count: Mapped[int] = mapped_column(Integer, default=0)
    sentiment_label: Mapped[str] = mapped_column(String(20), default="NEUTRAL")
    dominant_emotion: Mapped[str] = mapped_column(String(20), default="NEUTRAL")


class Article(Base):
    __tablename__ = "articles"

    id: Mapped[int] = mapped_column(primary_key=True)
    # url when present, else sha256 of the normalized text: some API items have no url.
    dedupe_key: Mapped[str] = mapped_column(String(600), unique=True)
    source: Mapped[str] = mapped_column(String(40))
    author: Mapped[str | None] = mapped_column(String(300))
    title: Mapped[str | None] = mapped_column(Text)
    text: Mapped[str] = mapped_column(Text)
    url: Mapped[str | None] = mapped_column(Text)
    published_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    fetched_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    prediction: Mapped[Prediction | None] = relationship(back_populates="article", uselist=False)
    # `search_vector` (generated tsvector + GIN index) is created in the migration.


Index("ix_articles_published_at", Article.published_at)


class Prediction(Base):
    __tablename__ = "predictions"

    article_id: Mapped[int] = mapped_column(ForeignKey("articles.id", ondelete="CASCADE"), primary_key=True)
    label: Mapped[str] = mapped_column(String(20))
    score: Mapped[float] = mapped_column(Float)
    sentiment_value: Mapped[float] = mapped_column(Float)
    emotion: Mapped[str] = mapped_column(String(20))
    emotion_score: Mapped[float] = mapped_column(Float)
    chunks: Mapped[list | None] = mapped_column(JSONB)
    model_version: Mapped[str] = mapped_column(String(120))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    article: Mapped[Article] = relationship(back_populates="prediction")


class SearchArticle(Base):
    """Which articles a search returned (an article can belong to many searches)."""

    __tablename__ = "search_articles"

    search_id: Mapped[int] = mapped_column(ForeignKey("searches.id", ondelete="CASCADE"), primary_key=True)
    article_id: Mapped[int] = mapped_column(ForeignKey("articles.id", ondelete="CASCADE"), primary_key=True)
