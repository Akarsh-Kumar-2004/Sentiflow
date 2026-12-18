from dotenv import load_dotenv
load_dotenv()

from fastapi import Depends, FastAPI, HTTPException, Query
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from . import repository, service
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
    try:
        return service.analyze_topic(session, model, topic_data, req.keyword, req.source, req.limit)
    except service.ServiceError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail)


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
