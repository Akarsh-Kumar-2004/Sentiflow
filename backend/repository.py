"""All SQL for SentiFlow lives here; the API only calls these functions."""
from __future__ import annotations

import hashlib
from collections import Counter
from datetime import datetime
from typing import Any

from sqlalchemy import func, select, text
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.orm import Session

from .db_models import Article, Prediction, Search, SearchArticle

MODEL_VERSION = "twitter-roberta-base-sentiment-latest+emotion-distilroberta"


def normalize_keyword(keyword: str) -> str:
    return " ".join(keyword.lower().split())


def dedupe_key(item: dict[str, Any]) -> str:
    url = (item.get("url") or "").strip()
    if url:
        return url[:600]
    digest = hashlib.sha256(" ".join(str(item.get("text", "")).lower().split()).encode()).hexdigest()
    return f"text:{digest}"


def parse_dt(value: Any) -> datetime | None:
    if not value:
        return None
    try:
        return datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return None


def existing_predictions(session: Session, keys: list[str]) -> dict[str, dict[str, Any]]:
    """Already-scored articles by dedupe key, so inference runs only on new ones."""
    if not keys:
        return {}
    rows = session.execute(
        select(Article.id, Article.dedupe_key, Prediction)
        .join(Prediction, Prediction.article_id == Article.id)
        .where(Article.dedupe_key.in_(keys))
    ).all()
    return {
        key: {
            "article_id": aid,
            "label": p.label,
            "score": p.score,
            "sentiment_value": p.sentiment_value,
            "emotion": p.emotion,
            "emotion_score": p.emotion_score,
        }
        for aid, key, p in rows
    }


def save_analysis(
    session: Session,
    keyword: str,
    source: str,
    scored: list[tuple[dict[str, Any], dict[str, Any], bool]],
    sentiment_label: str,
    dominant_emotion: str,
) -> Search:
    """scored = [(item, prediction, is_new)]. Upserts articles, predictions and links the search."""
    search = Search(
        keyword=keyword,
        keyword_norm=normalize_keyword(keyword),
        source=source,
        item_count=len(scored),
        new_count=sum(1 for _, _, is_new in scored if is_new),
        sentiment_label=sentiment_label,
        dominant_emotion=dominant_emotion,
    )
    session.add(search)
    session.flush()

    article_ids: dict[str, int] = {}
    for item, pred, is_new in scored:
        key = dedupe_key(item)
        stmt = (
            pg_insert(Article)
            .values(
                dedupe_key=key,
                source=item.get("source") or "unknown",
                author=item.get("author"),
                title=item.get("title"),
                text=item["text"],
                url=item.get("url"),
                published_at=parse_dt(item.get("published_at")),
            )
            .on_conflict_do_nothing(index_elements=["dedupe_key"])
        )
        session.execute(stmt)
        article_id = session.scalar(select(Article.id).where(Article.dedupe_key == key))
        article_ids[key] = article_id
        if is_new:
            session.execute(
                pg_insert(Prediction)
                .values(
                    article_id=article_id,
                    label=pred.get("label", "NEUTRAL"),
                    score=float(pred.get("score", 0.0)),
                    sentiment_value=float(pred.get("sentiment_value", 0.0)),
                    emotion=pred.get("emotion", "NEUTRAL"),
                    emotion_score=float(pred.get("emotion_score", 0.0)),
                    chunks=pred.get("chunks"),
                    model_version=MODEL_VERSION,
                )
                .on_conflict_do_nothing(index_elements=["article_id"])
            )

    for article_id in set(article_ids.values()):
        session.execute(
            pg_insert(SearchArticle)
            .values(search_id=search.id, article_id=article_id)
            .on_conflict_do_nothing()
        )
    session.commit()
    return search


def history(session: Session, limit: int = 20) -> list[dict[str, Any]]:
    rows = session.scalars(select(Search).order_by(Search.requested_at.desc()).limit(limit)).all()
    return [
        {
            "id": s.id,
            "keyword": s.keyword,
            "source": s.source,
            "requested_at": s.requested_at.isoformat(),
            "count": s.item_count,
            "new_articles": s.new_count,
            "sentiment_label": s.sentiment_label,
            "dominant_emotion": s.dominant_emotion,
        }
        for s in rows
    ]


def trend(session: Session, keyword: str, days: int = 30) -> list[dict[str, Any]]:
    """Daily label counts and mean sentiment for every distinct article ever returned for a keyword."""
    rows = session.execute(
        text(
            """
            WITH arts AS (
                SELECT DISTINCT sa.article_id
                FROM search_articles sa
                JOIN searches s ON s.id = sa.search_id
                WHERE s.keyword_norm = :kw
            )
            SELECT date_trunc('day', COALESCE(a.published_at, a.fetched_at))::date AS day,
                   count(*) AS total,
                   count(*) FILTER (WHERE p.label = 'POSITIVE') AS positive,
                   count(*) FILTER (WHERE p.label = 'NEGATIVE') AS negative,
                   count(*) FILTER (WHERE p.label = 'NEUTRAL')  AS neutral,
                   count(*) FILTER (WHERE p.label = 'MIXED')    AS mixed,
                   round(avg(p.sentiment_value)::numeric, 4)    AS avg_sentiment
            FROM arts
            JOIN articles a ON a.id = arts.article_id
            JOIN predictions p ON p.article_id = a.id
            WHERE COALESCE(a.published_at, a.fetched_at) >= now() - make_interval(days => :days)
            GROUP BY 1
            ORDER BY 1
            """
        ),
        {"kw": normalize_keyword(keyword), "days": days},
    ).mappings()
    return [
        {**dict(r), "day": r["day"].isoformat(), "avg_sentiment": float(r["avg_sentiment"])}
        for r in rows
    ]


def search_articles(session: Session, query: str, limit: int = 20) -> list[dict[str, Any]]:
    rows = session.execute(
        text(
            """
            SELECT a.title, a.url, a.source, a.published_at, p.label, p.emotion,
                   ts_rank(a.search_vector, q) AS rank
            FROM articles a
            JOIN predictions p ON p.article_id = a.id,
                 websearch_to_tsquery('english', :q) q
            WHERE a.search_vector @@ q
            ORDER BY rank DESC
            LIMIT :limit
            """
        ),
        {"q": query, "limit": limit},
    ).mappings()
    return [
        {**dict(r), "published_at": r["published_at"].isoformat() if r["published_at"] else None,
         "rank": float(r["rank"])}
        for r in rows
    ]
