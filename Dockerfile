FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HF_HOME=/models
WORKDIR /app
COPY pyproject.toml README.md ./
COPY rag3gpp ./rag3gpp
RUN pip install --no-cache-dir ".[models]" && useradd --create-home --uid 10001 clausebound
USER clausebound
EXPOSE 8080
HEALTHCHECK --interval=30s --timeout=5s --retries=3 CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8080/api/health',timeout=3)"
CMD ["python", "-m", "rag3gpp.api", "--chunks", "data/sample_chunks.jsonl", "--host", "0.0.0.0", "--port", "8080"]
