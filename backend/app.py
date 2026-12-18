from dotenv import load_dotenv
load_dotenv()
from collections import Counter

from fastapi import Depends, FastAPI, HTTPException, Query
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from . import repository
from .data_sources import TopicDataService
from .db import get_session
from .model import SentimentModel

app = FastAPI(title="SentiFlow API")
model = SentimentModel()
topic_data = TopicDataService()

class PredictionRequest(BaseModel):
    text: str

class TopicRequest(BaseModel):
    keyword: str
    source: str = Field(default="all", pattern="^(all|newsapi|gnews|twitter)$")
    limit: int = Field(default=50, ge=10, le=100)

@app.get("/")
def root():
    return {"message": "SentiFlow FastAPI is running"}

@app.post("/predict")
def predict(req: PredictionRequest):
    if not req.text.strip():
        raise HTTPException(status_code=400, detail="Text is empty")
    res = model.predict(req.text)
    return {
        "text": req.text,
        "label": res.get("label"),
        "score": float(res.get("score", 0.0)),
        "sentiment_value": float(res.get("sentiment_value", 0.0)),
        "emotion": res.get("emotion"),
        "emotion_score": float(res.get("emotion_score", 0.0)),
        "chunks": res.get("chunks", []),
    }


@app.post("/analyze_topic")
def analyze_topic(req: TopicRequest, session: Session = Depends(get_session)):
    keyword = req.keyword.strip()
    if not keyword:
        raise HTTPException(status_code=400, detail="Keyword is empty")

    fetch_result = topic_data.fetch(keyword=keyword, source=req.source, limit=req.limit)
    items = fetch_result["items"]
    errors = fetch_result["errors"]

    if not items and errors:
        raise HTTPException(
            status_code=502,
            detail={
                "message": "All selected sources failed.",
                "sources": errors,
            },
        )

    if not items:
        raise HTTPException(
            status_code=404,
            detail=(
                "No texts found. Add NEWSAPI_KEY or GNEWS_API_KEY for news, "
                "or install snscrape for Twitter scraping."
            ),
        )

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
        session, keyword, req.source, scored, sentiment_label, top_emotion
    )

    return {
        "search_id": search.id,
        "cached_count": len(enriched_items) - len(new_idx),
        "keyword": keyword,
        "source": req.source,
        "count": len(enriched_items),
        "sentiment_label": sentiment_label,
        "dominant_emotion": top_emotion,
        "emotion_breakdown": dict(emotion_counter),
        "source_errors": errors,
        "items": enriched_items,
    }


@app.get("/history")
def get_history(limit: int = Query(20, ge=1, le=100), session: Session = Depends(get_session)):
    return {"searches": repository.history(session, limit)}


@app.get("/topics/{keyword}/trend")
def get_trend(keyword: str, days: int = Query(30, ge=1, le=365), session: Session = Depends(get_session)):
    return {"keyword": keyword, "days": days, "points": repository.trend(session, keyword, days)}


@app.get("/articles/search")
def article_search(q: str = Query(..., min_length=2), limit: int = Query(20, ge=1, le=100),
                   session: Session = Depends(get_session)):
    return {"query": q, "results": repository.search_articles(session, q, limit)}
