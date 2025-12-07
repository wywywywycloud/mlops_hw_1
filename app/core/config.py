"""Application configuration.

Here we read environment variables and define simple settings object.
"""

from __future__ import annotations

import os
from pathlib import Path


class Settings:
    """Simple settings container.

    Attributes
    ----------
    api_key:
        Optional API key. If set, protected endpoints will require header ``X-API-Key``.
    models_dir:
        Directory where trained ML models are stored.
    """

    def __init__(self) -> None:
        self.api_key: str | None = os.getenv("API_KEY")
        base_dir = Path(os.getenv("MODELS_DIR", "models_storage"))
        base_dir.mkdir(parents=True, exist_ok=True)
        self.models_dir: Path = base_dir


settings = Settings()
