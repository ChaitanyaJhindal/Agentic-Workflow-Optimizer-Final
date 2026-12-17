# Multi-stage single-container build for GCP Cloud Run (React Pixel Office UI + FastAPI + MCP)
FROM node:20-slim AS frontend-builder
WORKDIR /frontend
COPY Target-MAS-Dataset-main/frontend/package*.json ./
RUN npm ci --no-audit --no-fund
COPY Target-MAS-Dataset-main/frontend/ ./
ARG VITE_STATIC_MODE=false
ARG VITE_API_BASE_URL=
ENV VITE_STATIC_MODE=$VITE_STATIC_MODE
ENV VITE_API_BASE_URL=$VITE_API_BASE_URL
RUN npm run build

FROM python:3.11-slim AS runtime
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8080 \
    LLM_PROVIDER=openrouter \
    OPTIMIZER_LLM_PROVIDER=openrouter \
    AWO_STORAGE_DIR=/tmp/awo_data \
    PYTHONPATH=/app:/app/Target-MAS-Dataset-main \
    AWO_FRONTEND_DIST_DIR=/app/Target-MAS-Dataset-main/frontend/dist

WORKDIR /app
COPY pyproject.toml requirements-render.txt ./
COPY awo/ ./awo/
COPY skills/ ./skills/
COPY Target-MAS-Dataset-main/ ./Target-MAS-Dataset-main/
COPY --from=frontend-builder /frontend/dist ./Target-MAS-Dataset-main/frontend/dist

RUN pip install --no-cache-dir -r requirements-render.txt

WORKDIR /app/Target-MAS-Dataset-main
EXPOSE 8080
CMD ["sh", "-c", "uvicorn api.main:app --host 0.0.0.0 --port ${PORT:-8080}"]
