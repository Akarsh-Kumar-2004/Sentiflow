import os
import sys
import time
from pathlib import Path

import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from wordcloud import WordCloud

# Make the repo root importable so we can reuse the backend package (models, data sources, DB code).
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
load_dotenv()

st.set_page_config(page_title="SentiFlow Dashboard", layout="wide")

st.title("SentiFlow - Real-Time Sentiment Intelligence")

# Streamlit Cloud exposes top-level secrets as environment variables; mirror them for local secrets.toml.
try:
    for _key in ("DATABASE_URL", "GNEWS_API_KEY", "NEWSAPI_KEY"):
        if _key not in os.environ and _key in st.secrets:
            os.environ[_key] = str(st.secrets[_key])
except Exception:
    pass

from backend import repository, service  # noqa: E402  (after env is ready: db.py reads DATABASE_URL)
from backend.data_sources import TopicDataService  # noqa: E402
from backend.db import SessionLocal  # noqa: E402
from backend.model import SentimentModel  # noqa: E402

ApiError = service.ServiceError  # kept so the error handling below reads the same


@st.cache_resource(show_spinner="Loading models (first start takes a few minutes)...")
def load_model():
    return SentimentModel()


@st.cache_resource
def load_topic_service():
    return TopicDataService()


@st.cache_resource(show_spinner=False)
def ensure_schema():
    """Create/upgrade tables once per server start (same migration the API uses)."""
    from alembic import command
    from alembic.config import Config

    cfg = Config(str(ROOT / "alembic.ini"))
    cfg.set_main_option("script_location", str(ROOT / "backend" / "migrations"))
    command.upgrade(cfg, "head")
    return True


try:
    ensure_schema()
except Exception as exc:
    st.error(f"Cannot reach the database. Check DATABASE_URL in the app secrets. ({exc})")
    st.stop()

model = load_model()
topic_data = load_topic_service()

# Sidebar
with st.sidebar:
    st.header("Actions")
    mode = st.radio("Mode:", ["Manual Text", "Topic Tracking", "Trends", "History"])
    autorefresh = st.checkbox("Auto-refresh predictions", value=False)
    refresh_interval = st.slider("Auto-refresh interval (seconds)", 5, 60, 15)


@st.cache_data
def fetch_prediction(text):
    return model.predict(text)


def fetch_topic(keyword, source, limit):
    # Not cached by Streamlit: the database remembers every article, so repeat searches skip scoring.
    with SessionLocal() as session:
        return service.analyze_topic(session, model, topic_data, keyword, source, limit)


def render_wordcloud(texts):
    joined = " ".join(str(text) for text in texts if str(text).strip()).strip()
    if not joined:
        st.info("No text available for the word cloud.")
        return
    st.image(
        WordCloud(width=800, height=400).generate(joined).to_image(),
        use_container_width=True,
    )


# =========================
# 🔹 MANUAL MODE
# =========================
if mode == "Manual Text":
    text = st.text_area("Enter text to analyze", height=150)

    if st.button("Analyze"):
        if text.strip() == "":
            st.warning("Please type a non-empty text")

        else:
            # 🔹 Single prediction
            try:
                with st.spinner("Analyzing text..."):
                    pred = fetch_prediction(text)
            except ApiError as exc:
                st.error(str(exc))
                st.stop()

            metrics = st.columns(4)
            metrics[0].metric("Sentiment", pred["label"])
            metrics[1].metric("Confidence", f"{pred['score']:.2f}")
            metrics[2].metric("Sentiment Score", f"{pred.get('sentiment_value', 0.0):.2f}")
            metrics[3].metric("Emotion", pred.get("emotion", "NEUTRAL"))

            # 🔥 Smart chunk splitting
            chunk_df = pd.DataFrame(
                [
                    {
                        "chunk": item.get("text"),
                        "label": item.get("sentiment_label", item.get("label")),
                        "emotion": item.get("emotion_label", item.get("emotion")),
                        "score": item.get("sentiment_score", item.get("score")),
                        "sentiment_value": item.get("sentiment_value"),
                    }
                    for item in pred.get("chunks", [])
                ]
            )

            # 🔥 Batch prediction (FAST)
            if not chunk_df.empty:

                st.subheader("Chunk-Level Breakdown")

                cols = st.columns(2)

                with cols[0]:
                    st.bar_chart(chunk_df["label"].value_counts())

                with cols[1]:
                    st.bar_chart(chunk_df["emotion"].value_counts())

                st.dataframe(chunk_df, use_container_width=True)

            # 🔹 Wordcloud
            st.subheader("Word Cloud")
            render_wordcloud([text])

            st.subheader("Analysis Snapshot")
            st.dataframe(pd.DataFrame([pred]), use_container_width=True)

            # 🔄 Auto refresh
            if autorefresh:
                for i in range(1, 10):
                    time.sleep(refresh_interval)
                    pred = fetch_prediction(text)
                    st.write(f"Refresh {i}: {pred}")



elif mode == "Topic Tracking":
    controls = st.columns([3, 1, 1])
    keyword = controls[0].text_input("Search keyword", placeholder="e.g. Tesla, IPL, iPhone")
    # source = controls[1].selectbox("Source", ["all", "newsapi", "gnews", "twitter"])
    source = controls[1].selectbox("Source", ["gnews", "newsapi", "all"])
    limit = controls[2].slider("Texts", 50, 100, 50, step=10)

    if st.button("Track Topic"):
        if not keyword.strip():
            st.warning("Enter a keyword to fetch and analyze real texts.")
        else:
            try:
                with st.spinner(
                    f"Fetching and analyzing {limit} texts for '{keyword}'..."
                ):
                    topic = fetch_topic(keyword, source, limit)
            except ApiError as exc:
                st.error(str(exc))
                st.stop()

            source_errors = topic.get("source_errors", {})

            if source_errors:
                st.warning("Some sources failed.")
                st.json(source_errors)

            metrics = st.columns(4)

            sentiment_label = topic.get("sentiment_label", "NEUTRAL")

            metrics[0].metric(
                "Texts analyzed",
                topic.get("count", 0)
            )

            metrics[1].metric(
                "Sentiment",
                sentiment_label
            )

            metrics[2].metric(
                "Dominant emotion",
                topic.get("dominant_emotion", "NEUTRAL")
            )

            metrics[3].metric(
                "Already scored (from DB)",
                topic.get("cached_count", 0)
            )

            emotion_df = pd.DataFrame(
                list(topic.get("emotion_breakdown", {}).items()),
                columns=["emotion", "count"],
            )

            if not emotion_df.empty:
                st.subheader("Emotion Breakdown")
                st.bar_chart(
                    emotion_df.set_index("emotion")
                )

            items_df = pd.DataFrame(
                topic.get("items", [])
            )

            st.subheader("Fetched Texts")

            if items_df.empty:
                st.info(
                    "No texts were found for this topic."
                )
            else:
                display_columns = [
                    "published_at",
                    "source",
                    "author",
                    "label",
                    "emotion",
                    "score",
                    "sentiment_value",
                    "text",
                ]

                display_columns = [
                    column
                    for column in display_columns
                    if column in items_df.columns
                ]

                st.dataframe(
                    items_df[display_columns],
                    use_container_width=True,
                )

                st.subheader("Topic Word Cloud")

                render_wordcloud(
                    items_df["text"].tolist()
                )


elif mode == "Trends":
    controls = st.columns([3, 1])
    keyword = controls[0].text_input("Tracked keyword", placeholder="Same keyword you used in Topic Tracking")
    days = controls[1].slider("Days", 7, 90, 30)

    if keyword.strip():
        try:
            with SessionLocal() as session:
                points = repository.trend(session, keyword.strip(), days)
        except Exception as exc:
            st.error(str(exc))
            st.stop()

        if not points:
            st.info("No stored articles for this keyword yet. Run Topic Tracking first.")
        else:
            df = pd.DataFrame(points)
            df["day"] = pd.to_datetime(df["day"])
            df = df.set_index("day")
            st.subheader("Articles per day by sentiment")
            st.bar_chart(df[["positive", "neutral", "negative", "mixed"]])
            st.subheader("Average sentiment (-1 negative to +1 positive)")
            st.line_chart(df[["avg_sentiment"]])
            st.dataframe(df.reset_index(), use_container_width=True)


elif mode == "History":
    try:
        with SessionLocal() as session:
            searches = repository.history(session, 50)
    except Exception as exc:
        st.error(str(exc))
        st.stop()

    if not searches:
        st.info("No searches yet.")
    else:
        st.subheader("Recent searches")
        st.dataframe(pd.DataFrame(searches), use_container_width=True)

    st.subheader("Search stored articles")
    q = st.text_input("Full-text query", placeholder='e.g. "price cut" -recall')
    if q.strip() and len(q.strip()) >= 2:
        try:
            with SessionLocal() as session:
                results = repository.search_articles(session, q.strip(), 20)
        except Exception as exc:
            st.error(str(exc))
            st.stop()
        st.dataframe(pd.DataFrame(results), use_container_width=True) if results else st.info("No matches.")
