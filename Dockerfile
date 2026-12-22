FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
ENV FASTEMBED_CACHE_PATH=/app/models
RUN python -c "from fastembed import TextEmbedding; TextEmbedding('BAAI/bge-small-en-v1.5')"
COPY *.py ./
COPY demo ./demo
ENV HOST=0.0.0.0 PUBLIC_DEMO=1 CORPUS_DIR=demo EMBED_MODEL=BAAI/bge-small-en-v1.5 RERANK_MODEL=none NO_LOG=1
CMD ["python", "app.py"]
