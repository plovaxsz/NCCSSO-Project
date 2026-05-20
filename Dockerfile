FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1
WORKDIR /workspace

# Copy requirements if present
COPY requirements.txt /workspace/
COPY requirements-dev.txt /workspace/

RUN apt-get update \
  && apt-get install -y --no-install-recommends build-essential git \
  && rm -rf /var/lib/apt/lists/*

RUN python -m pip install --upgrade pip
RUN pip install --no-cache-dir -r requirements.txt -r requirements-dev.txt || true

COPY . /workspace

CMD ["python", "main.py"]
