from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    api_base_url: str = "https://datasets-server.huggingface.co/rows"
    dataset_name: str = "c01dsnap/CIC-IDS2017"
    hf_token: str | None = None

    @field_validator("hf_token", mode="before")
    @classmethod
    def normalize_empty_token(cls, v):
        if isinstance(v, str) and not v.strip():
            return None
        return v


settings = Settings()