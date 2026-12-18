---
title: SentiFlow API
colorFrom: blue
colorTo: green
sdk: docker
app_port: 7860
pinned: false
---

# SentiFlow

Sentiment and emotion analysis for news and text, with history and trends stored in PostgreSQL 16.

- **Backend:** FastAPI + two Hugging Face models (RoBERTa sentiment, DistilRoBERTa emotion)
- **Database:** PostgreSQL 16 via SQLAlchemy 2 + psycopg 3, migrations with Alembic
- **Frontend:** Streamlit dashboard that talks to the API only

## How it works

`POST /analyze_topic` fetches articles (GNews / NewsAPI), looks each one up in Postgres by URL
(or a text hash when there is no URL), scores **only the new ones**, stores everything, and
returns the results. Repeat searches are fast and spend no API quota on re-scoring.

## Setup

```bash
python -m venv .venv && .venv\Scripts\activate
pip install -r backend/requirements.txt -r frontend/requirements.txt
cp .env.example .env        # then add GNEWS_API_KEY (and optionally NEWSAPI_KEY)
docker compose up -d db     # Postgres 16 on localhost:5432
alembic upgrade head        # create tables
```

## Run

```bash
uvicorn backend.app:app --reload --port 8000
streamlit run frontend/dashboard.py
```

## API

| Endpoint | Purpose |
|---|---|
| `POST /predict` `{"text": "..."}` | Score one text (chunk-level sentiment + emotion) |
| `POST /analyze_topic` `{"keyword", "source", "limit"}` | Fetch, score new articles, store, return |
| `GET /history?limit=20` | Recent searches |
| `GET /topics/{keyword}/trend?days=30` | Daily positive/negative/neutral counts + mean sentiment |
| `GET /articles/search?q=...` | Full-text search over stored articles (tsvector + GIN) |

## Tests

```bash
python -m pytest backend/test_api.py   # needs the db container + migrations; models are faked
```

## Deploying (all free)

1. **Database:** create a Neon project and copy the pooled connection string.
2. **API on a Hugging Face Space (Docker):** the `Dockerfile` bundles the models, runs
   `alembic upgrade head` on start and serves on port 7860. The front matter at the top of this
   README is what Hugging Face reads. In the Space's Settings > Variables and secrets add the secrets
   `DATABASE_URL`, `GNEWS_API_KEY` (and optionally `NEWSAPI_KEY`).
3. **Dashboard on Streamlit Community Cloud:** main file `frontend/dashboard.py`, requirements
   `frontend/requirements.txt`, and in Secrets: `API_URL = "https://<user>-<space>.hf.space"`.

Free Spaces sleep after about two days without traffic and wake on the next request, which takes a
minute while the models load.
