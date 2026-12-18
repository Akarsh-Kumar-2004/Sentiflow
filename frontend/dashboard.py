import os
import time

import pandas as pd
import requests
import streamlit as st
from dotenv import load_dotenv
from wordcloud import WordCloud

load_dotenv()


def _api_url() -> str:
    url = os.getenv("API_URL")
    if not url:
        try:
            url = st.secrets.get("API_URL")
        except Exception:
            url = None
    return (url or "http://localhost:8000").rstrip("/")


API_URL = _api_url()

st.set_page_config(page_title="SentiFlow Dashboard", layout="wide")

st.title("SentiFlow - Real-Time Sentiment Intelligence")

# Sidebar
with st.sidebar:
    st.header("Actions")
    mode = st.radio("Mode:", ["Manual Text", "Topic Tracking", "Trends", "History"])
    autorefresh = st.checkbox("Auto-refresh predictions", value=False)
    refresh_interval = st.slider("Auto-refresh interval (seconds)", 5, 60, 15)
    st.caption(f"API: {API_URL}")


class ApiError(Exception):
    pass


def _call(method, path, **kwargs):
    try:
        r = requests.request(method, f"{API_URL}{path}", timeout=180, **kwargs)
    except requests.RequestException as exc:
        raise ApiError(f"Cannot reach the SentiFlow API at {API_URL}: {exc}") from exc
    if not r.ok:
        try:
            detail = r.json().get("detail", r.text)
        except ValueError:
            detail = r.text
        raise ApiError(f"API error {r.status_code}: {detail}")
    return r.json()


@st.cache_data(show_spinner=False)
def fetch_prediction(text):
    return _call("POST", "/predict", json={"text": text})


def fetch_topic(keyword, source, limit):
    # Not cached here: the API stores every search and skips re-scoring known articles.
    return _call("POST", "/analyze_topic", json={"keyword": keyword, "source": source, "limit": limit})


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
            points = _call("GET", f"/topics/{requests.utils.quote(keyword.strip(), safe='')}/trend",
                           params={"days": days})["points"]
        except ApiError as exc:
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
        searches = _call("GET", "/history", params={"limit": 50})["searches"]
    except ApiError as exc:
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
            results = _call("GET", "/articles/search", params={"q": q.strip()})["results"]
        except ApiError as exc:
            st.error(str(exc))
            st.stop()
        st.dataframe(pd.DataFrame(results), use_container_width=True) if results else st.info("No matches.")
