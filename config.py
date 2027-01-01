"""Application configuration loaded from environment variables."""

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


load_dotenv()


@dataclass(frozen=True)
class Settings:
    google_api_key: str | None = os.getenv("GOOGLE_API_KEY")
    google_model: str = os.getenv("GOOGLE_MODEL", "gemini-3.5-flash-lite")
    data_dir: Path = Path(os.getenv("DATA_DIR", "data"))


settings = Settings()
