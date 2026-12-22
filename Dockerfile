#Python base image
FROM python:3.11-slim

# Root to the directory for the DOCKER
WORKDIR /app

# Install packages before copying the code so this layer stays cached
# and only reruns when requirements.txt changes
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Install package named gettext-base. Deletes package index
# Files in envsbust to keep image small
RUN apt-get update && apt-get install -y --no-install-recommends \
    gettext-base \
    && rm -rf /var/lib/apt/lists/*

# Copy the rest of the project (see .dockerignore for what is left out)
COPY . .

# Shell form so ${PORT} expands: Render sets PORT; locally it falls back to 8000.
# "exec" makes gunicorn PID 1 so it receives shutdown signals.
CMD exec gunicorn src.main:app --workers 1 --worker-class uvicorn.workers.UvicornWorker --bind 0.0.0.0:${PORT:-8000}


