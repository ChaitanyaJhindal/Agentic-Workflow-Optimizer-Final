FROM python:3.11-slim

WORKDIR /app

COPY pyproject.toml /app/pyproject.toml
COPY awo /app/awo
COPY skills /app/skills

RUN pip install --no-cache-dir -e .

ENV AWO_STORAGE_DIR=/data/awo
VOLUME ["/data/awo"]

EXPOSE 8100

CMD ["awo", "proxy", "--host", "0.0.0.0", "--port", "8100"]
