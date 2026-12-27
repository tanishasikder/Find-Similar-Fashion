from pathlib import Path
from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    direct: Path = Path(__file__).resolve().parent

