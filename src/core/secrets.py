import os
from functools import lru_cache
import google.auth
from google.cloud import secretmanager

@lru_cache
def get_secret(name: str) -> str:
    # 1. Use an environment variable if one exists (Cloud Run, CI, tests)
    if name in os.environ:
        return os.environ[name]

    # 2. Otherwise fetch it from Secret Manager
    _, project_id = google.auth.default()
    client = secretmanager.SecretManagerServiceClient()
    path = f"projects/{project_id}/secrets/{name}/versions/latest"
    response = client.access_secret_version(request={"name": path})
    return response.payload.data.decode("utf-8")