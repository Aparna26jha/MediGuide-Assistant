"""Application configuration loaded from environment variables."""

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


ROOT_DIR = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(ROOT_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    gemini_api_key: str = ""
    gemini_model: str = "gemini-flash-latest"
    embedding_model: str = "gemini-embedding-001"
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    chroma_persist_dir: str = str(ROOT_DIR / "chroma_db")
    data_dir: str = str(ROOT_DIR / "data")
    top_k: int = 4
    chunk_size: int = 900
    chunk_overlap: int = 150


@lru_cache
def get_settings() -> Settings:
    return Settings()
