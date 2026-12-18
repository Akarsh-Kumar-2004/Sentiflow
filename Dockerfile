# Hugging Face Space (Docker SDK): serves the FastAPI backend on port 7860.
FROM python:3.12-slim

RUN useradd -m -u 1000 user
USER user
ENV PATH=/home/user/.local/bin:$PATH \
    HF_HOME=/home/user/.cache/huggingface \
    PYTHONUNBUFFERED=1
WORKDIR /home/user/app

# CPU-only PyTorch keeps the image small; the requirements file then sees it as installed.
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
COPY --chown=user backend/requirements.txt backend/requirements.txt
RUN pip install --no-cache-dir -r backend/requirements.txt

# Download both models at build time so the Space starts quickly.
RUN python -c "from transformers import pipeline; \
pipeline('text-classification', model='cardiffnlp/twitter-roberta-base-sentiment-latest'); \
pipeline('text-classification', model='j-hartmann/emotion-english-distilroberta-base')"

COPY --chown=user __init__.py alembic.ini ./
COPY --chown=user backend backend

EXPOSE 7860
CMD ["sh", "-c", "alembic upgrade head && uvicorn backend.app:app --host 0.0.0.0 --port 7860"]
