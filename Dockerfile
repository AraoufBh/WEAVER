# CPU only. Build: docker build -t weaver .   Smoke test: docker run --rm weaver
FROM python:3.13-slim-bookworm
RUN apt-get update && apt-get install -y --no-install-recommends git libgomp1 && rm -rf /var/lib/apt/lists/*
WORKDIR /weaver
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
CMD ["sh", "-c", "python -m pytest -q tests && python scripts/smoke.py"]
