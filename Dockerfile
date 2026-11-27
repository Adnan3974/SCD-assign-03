FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/app/.cache/huggingface \
    CHROMA_DIR=/app/.chroma \
    TRACES_PATH=/app/traces/traces.jsonl \
    QUERY_LOG_PATH=/app/traces/traces.jsonl

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu && \
    pip install --no-cache-dir -r requirements.txt

# Pre-cache all-MiniLM-L6-v2 inside the image so pods start quickly without internet download
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2')"

COPY src ./src
COPY scripts ./scripts
COPY data ./data
COPY eval ./eval
COPY config ./config

RUN mkdir -p /app/.chroma /app/traces /app/shared /chroma/data && \
    useradd --create-home appuser && \
    chown -R appuser:appuser /app /chroma

USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')" || exit 1

CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
