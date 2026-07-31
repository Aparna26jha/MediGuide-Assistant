FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

COPY backend/requirements.txt /app/backend/requirements.txt
COPY frontend/requirements.txt /app/frontend/requirements.txt
RUN pip install --no-cache-dir -r /app/backend/requirements.txt -r /app/frontend/requirements.txt

COPY backend /app/backend
COPY frontend /app/frontend
COPY data /app/data
COPY scripts /app/scripts

RUN chmod +x /app/scripts/start.sh

ENV PYTHONPATH=/app/backend
ENV DATA_DIR=/app/data
ENV CHROMA_PERSIST_DIR=/app/chroma_db
ENV FRONTEND_API_URL=http://127.0.0.1:8000
ENV API_PORT=8000
ENV PORT=8501

EXPOSE 8501 8000

CMD ["/app/scripts/start.sh"]
