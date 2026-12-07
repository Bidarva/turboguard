# Small serving image: FastAPI + ONNX Runtime, no training libraries
FROM python:3.12-slim AS runtime
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app
COPY api/requirements.txt .
RUN pip install -r requirements.txt
COPY turboguard/ turboguard/
COPY api/ api/
COPY models/model.onnx models/meta.json models/
# Run as a non-root user (Kubernetes securityContext also enforces this)
RUN useradd --uid 10001 --no-create-home app
USER 10001
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')"
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
