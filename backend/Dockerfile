# Production FastAPI Backend for Google Cloud Run
# Build from repository root:
#   docker build -f backend/Dockerfile -t ca-master-backend .

FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PORT=8080 \
    DATABASE_PATH=/app/data/mastery.db \
    DEV_AUTH_BYPASS=false \
    USE_LOCAL_STATE=false \
    MEDIA_MODE=gcs_signed

WORKDIR /app

# Install Python dependencies first for layer caching
COPY backend/requirements.txt /app/backend/requirements.txt
RUN pip install --upgrade pip && pip install -r /app/backend/requirements.txt

# Copy backend code and bake strictly read-only SQLite corpus DB
COPY backend/app /app/backend/app
COPY data/mastery.db /app/data/mastery.db

# Enforce read-only permissions on mastery.db and run as non-root user
RUN useradd --create-home --shell /usr/sbin/nologin appuser \
    && chmod 444 /app/data/mastery.db \
    && chown -R appuser:appuser /app/backend

USER appuser

EXPOSE 8080

CMD ["sh", "-c", "uvicorn backend.app.main:app --host 0.0.0.0 --port ${PORT:-8080} --workers 1"]
