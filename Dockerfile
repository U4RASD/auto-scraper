FROM python:3.13-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    libxml2-dev \
    libxslt1-dev \
    gcc \
    wget \
    gnupg \
    fonts-liberation \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir \
    httpx \
    requests \
    beautifulsoup4 \
    lxml \
    parsel \
    selectolax \
    playwright \
    && playwright install --with-deps chromium

COPY runner.py /runner.py

WORKDIR /work
ENTRYPOINT ["python", "/runner.py"]
