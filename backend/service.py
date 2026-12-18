"""Fetch -> skip already-scored articles -> score the new ones -> store -> summarize.

Used by both the FastAPI endpoint and the Streamlit dashboard, so there is one copy of the logic.
"""
from __future__ import annotations

from collections import Counter
from typing import Any

from sqlalchemy.orm import Session

from . import repository


class ServiceError(Exception):
    def __init__(self, status_code: int, detail: Any):
        super().__init__(str(detail))
        self.status_code = status_code
        self.detail = detail


def analyze_topic(session: Session, model, topic_data, keyword: str, source: str, limit: int) -> dict[str, Any]:
    keyword = keyword.strip()
    if not keyword:
        raise ServiceError(400, "Keyword is empty")

    fetch_result = topic_data.fetch(keyword=keyword, source=source, limit=limit)
    items = fetch_result["items"]
    errors = fetch_result["errors"]

    if not items and errors:
        raise ServiceError(502, {"message": "All selected sources failed.", "sources": errors})

    if not items:
        raise ServiceError(404, "No texts found. Add a GNEWS_API_KEY (or NEWSAPI_KEY) and try another keyword.")

    # Only run the models on articles we have not scored before.
    keys = [repository.dedupe_key(item) for item in items]
    known = repository.existing_predictions(session, keys)
    new_idx = [i for i, key in enumerate(keys) if key not in known]
    fresh = model.predict_batch([items[i]["text"] for i in new_idx])
    fresh_by_idx = dict(zip(new_idx, fresh))

    enriched_items = []
    scored = []
    emotion_counter: Counter[str] = Counter()
    label_counter: Counter[str] = Counter()

    for i, (item, key) in enumerate(zip(items, keys)):
        is_new = i in fresh_by_idx
        prediction = fresh_by_idx[i] if is_new else known[key]
        emotion = prediction.get("emotion", "NEUTRAL")
        label = prediction.get("label", "NEUTRAL")
        emotion_counter[emotion] += 1
        label_counter[label] += 1
        scored.append((item, prediction, is_new))
        enriched_items.append(
            {
                **item,
                "label": label,
                "score": float(prediction.get("score", 0.0)),
                "sentiment_value": float(prediction.get("sentiment_value", 0.0)),
                "emotion": emotion,
                "emotion_score": float(prediction.get("emotion_score", 0.0)),
                "cached": not is_new,
            }
        )

    sentiment_label = label_counter.most_common(1)[0][0] if label_counter else "NEUTRAL"
    top_emotion = emotion_counter.most_common(1)[0][0] if emotion_counter else "NEUTRAL"

    search = repository.save_analysis(
        session, keyword, source, scored, sentiment_label, top_emotion
    )

    return {
        "search_id": search.id,
        "cached_count": len(enriched_items) - len(new_idx),
        "keyword": keyword,
        "source": source,
        "count": len(enriched_items),
        "sentiment_label": sentiment_label,
        "dominant_emotion": top_emotion,
        "emotion_breakdown": dict(emotion_counter),
        "source_errors": errors,
        "items": enriched_items,
    }
