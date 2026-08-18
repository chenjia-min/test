# 读取.env
from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_name: str = "Data Agent"
    environment: str = "development"
    model_timeout_seconds: float = 10.0

    model_api_key: str = ""
    model_base_url: str = ""
    model_name: str = ""
    max_tool_rounds: int = 5

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


@lru_cache
def get_settings() -> Settings:
    return Settings()
