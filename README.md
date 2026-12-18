# SentiFlow

**Real-time sentiment and emotion intelligence for news.**
Search any topic, and SentiFlow pulls the latest articles, scores each one for **sentiment** (positive / neutral / negative) and **emotion** (anger, fear, joy, ...), stores the results in PostgreSQL, and shows how public mood around a topic changes over time.

**Live demo:** https://sentiflow-uchc7xmasvswttaazapp6qq.streamlit.app/

> The first load after a period of inactivity can take a minute or two, because the app sleeps when idle and reloads the ML models on wake-up.

## Screenshots

Topic Tracking for the keyword "CJP": sentiment, dominant emotion, emotion breakdown, and how many results were already scored in the database.

![Topic Tracking overview](docs/dashboard-overview.png)

Every fetched article with its sentiment label, emotion and scores, plus a word cloud of the topic.

![Scored articles and word cloud](docs/dashboard-table-wordcloud.webp)

## What it does

| Feature | Description |
|---|---|
| **Topic Tracking** | Enter a keyword, fetch the latest news (GNews / NewsAPI), and get sentiment, dominant emotion, an emotion breakdown chart, and every article with its scores. |
| **Manual Text** | Paste any text and see its sentiment and emotion, scored chunk by chunk. |
| **Trends** | Daily positive / negative / neutral counts and mean sentiment for a keyword across stored searches. |
| **History** | Every past search, plus full-text search over all stored articles. |

## Architecture

```
            News APIs (GNews, NewsAPI)
                      |
                      v
   +------------------------------------------+
   |  backend/service.py  (shared core logic) |
   |  fetch -> skip known -> score new -> save|
   +---------+--------------------+-----------+
             |                    |
   Streamlit dashboard       FastAPI service
   (production, imports      (same logic over HTTP,
    the backend directly)     runs locally)
             |                    |
             +---------+----------+
                       v
        PostgreSQL 16 (Neon in production)
```

Both the dashboard and the API call one shared module, so the behaviour is identical whichever you use.

### Technical highlights

- **Two transformer models, run on CPU:**
  - Sentiment: [`cardiffnlp/twitter-roberta-base-sentiment-latest`](https://huggingface.co/cardiffnlp/twitter-roberta-base-sentiment-latest)
  - Emotion: [`j-hartmann/emotion-english-distilroberta-base`](https://huggingface.co/j-hartmann/emotion-english-distilroberta-base)
  - Long texts are split into chunks, scored per chunk, then aggregated.
- **Score each article only once.** Every article gets a dedupe key (its URL, or a hash of its text when there is no URL). On each search the app looks the keys up in Postgres and sends **only unseen articles** to the models. Repeat searches are fast, and the dashboard shows how many results came "from DB".
- **Relational schema** (SQLAlchemy 2.0): `searches`, `articles`, `predictions` (sentiment, emotion, per-chunk JSONB, model version) and a `search_articles` link table. Schema changes are versioned with **Alembic** migrations.
- **Full-text search** over stored articles using PostgreSQL `tsvector` with a GIN index.
- **Graceful source handling:** if one news source fails or hits its quota, the other still works and the error is reported instead of crashing.
- **Tested:** API tests run against a real Postgres with the ML models faked, so they are fast and deterministic.

## Tech stack

| Layer | Tools |
|---|---|
| ML | Hugging Face Transformers, PyTorch (CPU) |
| Backend | Python, FastAPI, Uvicorn |
| Database | PostgreSQL 16, SQLAlchemy 2, psycopg 3, Alembic |
| Frontend | Streamlit, pandas, WordCloud |
| Data | GNews API, NewsAPI |
| Infra | Streamlit Community Cloud (app), Neon (hosted Postgres), Docker Compose (local DB) |

## Project structure

```
backend/
  app.py            FastAPI endpoints
  service.py        shared fetch -> score -> store logic
  model.py          the two Hugging Face models
  data_sources.py   GNews / NewsAPI clients
  repository.py     all database queries (history, trends, search)
  db.py, db_models.py   engine and ORM models
  migrations/       Alembic migrations
  test_api.py, test_model.py
frontend/
  dashboard.py      Streamlit app
docker-compose.yml  local Postgres 16
```

## Run it locally

You need Python 3.11+, Docker (for Postgres), and a free [GNews API key](https://gnews.io).

```bash
git clone https://github.com/Akarsh-Kumar-2004/Sentiflow.git
cd Sentiflow
python -m venv .venv && .venv\Scripts\activate      # Windows
pip install -r backend/requirements.txt -r frontend/requirements.txt
cp .env.example .env          # add GNEWS_API_KEY (NEWSAPI_KEY optional)
docker compose up -d db       # Postgres 16 on localhost:5432
alembic upgrade head          # create the tables
```

The first run downloads both models (about 1.5 GB).

### Start the dashboard

```bash
streamlit run frontend/dashboard.py
```

### Start the FastAPI service (runs locally)

The REST API is **not deployed**. It runs on your machine and exposes the same logic as the dashboard over HTTP, which is useful for scripts or other clients.

```bash
uvicorn backend.app:app --reload --port 8000
```

Interactive docs are then at http://localhost:8000/docs.

| Endpoint | Purpose |
|---|---|
| `POST /predict` `{"text": "..."}` | Score one text (chunk-level sentiment and emotion) |
| `POST /analyze_topic` `{"keyword", "source", "limit"}` | Fetch, score new articles, store, return |
| `GET /history?limit=20` | Recent searches |
| `GET /topics/{keyword}/trend?days=30` | Daily positive / negative / neutral counts and mean sentiment |
| `GET /articles/search?q=...` | Full-text search over stored articles |

### Run the tests

```bash
python -m pytest backend/test_api.py     # needs the db container + migrations; models are faked
```

## Deployment

The live app runs for free:

1. **Database:** a [Neon](https://neon.tech) Postgres project (use the pooled connection string).
2. **Dashboard:** [Streamlit Community Cloud](https://share.streamlit.io), main file `frontend/dashboard.py`, with these secrets:

   ```toml
   DATABASE_URL = "postgresql://...-pooler.../neondb?sslmode=require"
   GNEWS_API_KEY = "..."
   ```

The dashboard imports the `backend` package directly, so the models run inside the Streamlit app and it creates or upgrades the tables on start. No separate API server is needed in production.

## Design decisions

- **Why no hosted API?** A FastAPI service needs its own host with enough RAM for two transformer models. The free tiers I tried (Render 512 MB, Hugging Face Docker/CPU) did not fit, so production runs the same shared code inside Streamlit and the API stays available locally.
- **Why Postgres over SQLite?** Concurrent access, real full-text search, JSONB, and a hosted free tier (Neon) that survives app restarts, which Streamlit's ephemeral disk does not.

## Author

Akarsh Kumar - [GitHub](https://github.com/Akarsh-Kumar-2004)
