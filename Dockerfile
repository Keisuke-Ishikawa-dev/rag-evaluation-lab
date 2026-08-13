FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
COPY data ./data
RUN pip install --no-cache-dir . && useradd --create-home --uid 10001 appuser && mkdir -p /app/workspace && chown -R appuser:appuser /app
USER appuser
EXPOSE 8080
CMD ["uvicorn", "rag_eval.web:app", "--host", "0.0.0.0", "--port", "8080"]
