# SentiFlow

**Live demo:** https://sentiflow-uchc7xmasvswttaazapp6qq.streamlit.app/

Sentiment and emotion analysis for news and text, with history and trends stored in PostgreSQL 16.

- **Backend:** FastAPI + two Hugging Face models (RoBERTa sentiment, DistilRoBERTa emotion)
- **Database:** PostgreSQL 16 via SQLAlchemy 2 + psycopg 3, migrations with Alembic
- **Frontend:** Streamlit dashboard (runs the models in-process, shares the `backend` package)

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

## Deploying (free)

1. **Database:** create a Neon project and copy the pooled connection string.
2. **Dashboard on Streamlit Community Cloud** ([live app](https://sentiflow-uchc7xmasvswttaazapp6qq.streamlit.app/)): main file `frontend/dashboard.py`. In the app's Secrets add:

   ```toml
   DATABASE_URL = "postgresql://...-pooler.../neondb?sslmode=require"
   GNEWS_API_KEY = "..."
   ```

   The dashboard imports the `backend` package directly, so the models run inside the Streamlit app
   and it creates/upgrades the tables on start. The FastAPI service in `backend/app.py` is the same
   logic as an HTTP API for local use or other clients; it is not needed in production.

The first start downloads the models (about 1.5 GB), so it takes a few minutes. Streamlit apps
sleep after inactivity and wake on the next visit.
