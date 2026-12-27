# Dockerfile chuẩn Production cho Dịch vụ REST API Chấm điểm Tín dụng (FastAPI + LOS)
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

# Cài libgomp1 cần thiết cho LightGBM / XGBoost / CatBoost trên Debian slim
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Tạo user non-root đảm bảo an toàn bảo mật triển khai ngân hàng
RUN useradd --create-home --shell /bin/bash appuser
WORKDIR /app

COPY requirements_api.txt .
RUN pip install --upgrade pip && pip install -r requirements_api.txt

COPY credit_risk_utils.py api.py ./
COPY artifacts ./artifacts

RUN chown -R appuser:appuser /app
USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "2"]
