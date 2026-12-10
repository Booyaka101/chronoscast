"""Configuration management for ChronosCast."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field


class Settings(BaseModel):
    """Runtime settings loaded from an optional JSON config file and environment variables."""

    ha_url: str = ""
    ha_token: str = ""
    ha_db_path: str = ""
    emhass_url: str = ""
    open_meteo_lat: float = 52.52
    open_meteo_lon: float = 13.41
    model_id: str = "amazon/chronos-3-base"
    device: str = "auto"
    port: int = 8790
    host: str = "127.0.0.1"
    ollama_url: str = ""
    ollama_model: str = "llama3.2"
    data_dir: Path = Path("data")
    tariff_per_kwh: float = 0.28
    currency: str = "USD"
    publish_interval_minutes: int = 30
    calendar_entities: list[str] = Field(default_factory=list)


_ENV_ALIASES: dict[str, tuple[str, ...]] = {
    "ha_url": ("CHRONOSCAST_HA_URL", "HA_URL"),
    "ha_token": ("CHRONOSCAST_HA_TOKEN", "HA_TOKEN"),
    "ha_db_path": ("CHRONOSCAST_HA_DB_PATH", "HA_DB_PATH"),
    "emhass_url": ("CHRONOSCAST_EMHASS_URL", "EMHASS_URL"),
    "open_meteo_lat": ("CHRONOSCAST_OPEN_METEO_LAT",),
    "open_meteo_lon": ("CHRONOSCAST_OPEN_METEO_LON",),
    "model_id": ("CHRONOSCAST_MODEL_ID",),
    "device": ("CHRONOSCAST_DEVICE",),
    "port": ("CHRONOSCAST_PORT",),
    "host": ("CHRONOSCAST_HOST",),
    "ollama_url": ("CHRONOSCAST_OLLAMA_URL", "OLLAMA_URL"),
    "ollama_model": ("CHRONOSCAST_OLLAMA_MODEL",),
    "data_dir": ("CHRONOSCAST_DATA_DIR",),
    "tariff_per_kwh": ("CHRONOSCAST_TARIFF_PER_KWH",),
    "currency": ("CHRONOSCAST_CURRENCY",),
    "publish_interval_minutes": ("CHRONOSCAST_PUBLISH_INTERVAL_MINUTES",),
    "calendar_entities": ("CHRONOSCAST_CALENDAR_ENTITIES",),
}


def _parse_calendar_entities(raw: str) -> list[str]:
    stripped = raw.strip()
    if not stripped:
        return []
    if stripped.startswith("["):
        loaded = json.loads(stripped)
        if isinstance(loaded, list):
            return [str(item).strip() for item in loaded if str(item).strip()]
    return [part.strip() for part in stripped.split(",") if part.strip()]


def _load_config_file() -> dict[str, Any]:
    candidates: list[Path] = []
    explicit = os.environ.get("CHRONOSCAST_CONFIG", "").strip()
    if explicit:
        candidates.append(Path(explicit))
    candidates.append(Path("chronoscast.json"))
    for path in candidates:
        if path.is_file():
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    return data
            except (OSError, json.JSONDecodeError):
                return {}
    return {}


def load_settings() -> Settings:
    """Build Settings from optional config file and environment variables without caching."""
    values: dict[str, Any] = _load_config_file()
    for field_name, env_names in _ENV_ALIASES.items():
        for env_name in env_names:
            raw = os.environ.get(env_name)
            if raw is None or raw == "":
                continue
            if field_name == "calendar_entities":
                values[field_name] = _parse_calendar_entities(raw)
            elif field_name == "data_dir":
                values[field_name] = Path(raw)
            else:
                values[field_name] = raw
            break
    return Settings(**values)


def get_settings(*, refresh: bool = False) -> Settings:
    """Return process settings, reading CHRONOSCAST_* and standard HA/EMHASS/Ollama env vars."""
    _ = refresh
    return load_settings()
