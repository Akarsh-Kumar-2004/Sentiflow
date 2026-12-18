"""API + Postgres tests. Needs the docker-compose db running and `alembic upgrade head` applied.
The HuggingFace pipelines and news fetching are faked so no model download or API key is needed."""
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import text

import backend.model as model_module


def _fake_pipeline(task, model=None, top_k=None):
    is_emotion = "emotion" in (model or "")

    def run(chunk):
        good = "great" in chunk.lower()
        if is_emotion:
            return [[{"label": "joy" if good else "anger", "score": 0.9}, {"label": "neutral", "score": 0.1}]]
        pos, neg = (0.9, 0.05) if good else (0.05, 0.9)
        return [[{"label": "LABEL_2", "score": pos}, {"label": "LABEL_0", "score": neg}, {"label": "LABEL_1", "score": 0.05}]]

    return run


model_module.pipeline = _fake_pipeline

from backend import app as app_module  # noqa: E402
from backend.db import engine  # noqa: E402

KEYWORD = "pytest-widgets"
ITEMS = [
    {"source": "GNews", "author": "A", "title": "Widgets are great", "text": "Widgets are great",
     "url": "https://example.test/pytest/1", "published_at": "2026-12-01T10:00:00Z"},
    {"source": "GNews", "author": "B", "title": "Widget recall", "text": "Widget recall angers buyers",
     "url": "https://example.test/pytest/2", "published_at": "2026-12-02T10:00:00Z"},
    # a "KeyError-prone" article: no url, no author, no date
    {"source": "GNews", "author": None, "title": None, "text": "Widgets are great again",
     "url": None, "published_at": None},
]


@pytest.fixture(autouse=True)
def clean_db(monkeypatch):
    monkeypatch.setattr(app_module.topic_data, "fetch", lambda **kw: {"items": [dict(i) for i in ITEMS], "errors": {}})
    def wipe():
        with engine.begin() as c:
            c.execute(text("DELETE FROM searches WHERE keyword_norm = :k"), {"k": KEYWORD})
            c.execute(text("DELETE FROM articles WHERE dedupe_key LIKE 'https://example.test/pytest/%' "
                           "OR text = 'Widgets are great again'"))
    wipe()
    yield
    wipe()


client = TestClient(app_module.app)


def test_second_search_reuses_stored_predictions():
    first = client.post("/analyze_topic", json={"keyword": KEYWORD, "limit": 10}).json()
    assert first["count"] == 3 and first["cached_count"] == 0

    calls = []
    real = app_module.model.predict_batch
    app_module.model.predict_batch = lambda texts: calls.append(len(texts)) or real(texts)
    try:
        second = client.post("/analyze_topic", json={"keyword": KEYWORD.upper(), "limit": 10}).json()
    finally:
        app_module.model.predict_batch = real
    assert second["cached_count"] == 3
    assert calls == [0]  # nothing was re-scored


def test_trend_and_history():
    client.post("/analyze_topic", json={"keyword": KEYWORD, "limit": 10})
    points = client.get(f"/topics/{KEYWORD}/trend", params={"days": 365}).json()["points"]
    assert sum(p["total"] for p in points) == 3
    assert sum(p["positive"] for p in points) == 2 and sum(p["negative"] for p in points) == 1

    hist = client.get("/history").json()["searches"]
    assert hist[0]["keyword"] == KEYWORD and hist[0]["count"] == 3


def test_full_text_search():
    client.post("/analyze_topic", json={"keyword": KEYWORD, "limit": 10})
    results = client.get("/articles/search", params={"q": "recall"}).json()["results"]
    assert any("recall" in (r["title"] or "").lower() for r in results)
