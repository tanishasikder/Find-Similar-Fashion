#Python base image
FROM python:3.11-slim
FROM redis:8.2.0

# Root to the directory for the DOCKER
WORKDIR /app

# Install packages before copying the code so this layer stays cached
# and only reruns when requirements.txt changes
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Install package named gettext-base. Deletes package index
# Files in envsbust to keep image small
RUN apt-get ipdate && apt-get install -y --no-install-recommends python3 \
    && rm -rf /var/lib/apt/lists/*

# Copy the rest of the project (see .dockerignore for what is left out)
COPY . .

ENTRYPOINT [ "python3", "/entrypoint.py" ]
CMD ["gunicorn", "src.main:app", "--workers", "3", "--worker-class", "uvicorn.workers.UvicornWorker", "--bind", "0.0.0.0:8000"]


