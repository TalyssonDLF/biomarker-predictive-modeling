FROM python:3.12-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 tesseract-ocr tesseract-ocr-eng && rm -rf /var/lib/apt/lists/*
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir ".[demo]"
RUN useradd --create-home --uid 10001 demo
USER demo
EXPOSE 8000
CMD ["python","-m","uvicorn","biomarker_modeling.demo_api:app","--host","0.0.0.0","--port","8000"]
