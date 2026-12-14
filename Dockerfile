FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY pyproject.toml README.md ./
COPY src ./src
COPY frontend ./frontend

RUN pip install --upgrade pip && pip install .

RUN mkdir -p /app/data/cache

EXPOSE 8000 8501

CMD ["uvicorn", "stock_intel.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
