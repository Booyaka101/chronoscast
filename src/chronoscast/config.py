"""Configuration management for ChronosCast."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, field_validator


class Settings(BaseModel):
    """Runtime settings loaded from an optional JSON config file, persisted settings.json, and env vars."""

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
    tariff_profile: str = "tou_peak_offpeak"
    export_tariff_per_kwh: float = 0.08
    standing_charge_per_day: float = 0.45
    pv_dampening: float = 1.0
    conformal_calibrate: bool = False
    ha_tariff_entity: str = ""
    ha_pv_forecast_entity: str = ""
    timezone: str = "UTC"
    currency: str = "USD"
    publish_interval_minutes: int = 30
    calendar_entities: list[str] = Field(default_factory=list)
    inference_backend: str = "torch"
    onnx_model_path: str = ""
    onnx_quantization: str = "int8"

    @field_validator("port")
    @classmethod
    def _reject_reserved_port(cls, value: int) -> int:
        if value == 8787:
            raise ValueError("Port 8787 is reserved and not allowed; use 8790.")
        return value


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
    "tariff_profile": ("CHRONOSCAST_TARIFF_PROFILE",),
    "export_tariff_per_kwh": ("CHRONOSCAST_EXPORT_TARIFF_PER_KWH",),
    "standing_charge_per_day": ("CHRONOSCAST_STANDING_CHARGE_PER_DAY",),
    "pv_dampening": ("CHRONOSCAST_PV_DAMPENING",),
    "conformal_calibrate": ("CHRONOSCAST_CONFORMAL_CALIBRATE",),
    "ha_tariff_entity": ("CHRONOSCAST_HA_TARIFF_ENTITY",),
    "ha_pv_forecast_entity": ("CHRONOSCAST_HA_PV_FORECAST_ENTITY",),
    "timezone": ("CHRONOSCAST_TIMEZONE",),
    "currency": ("CHRONOSCAST_CURRENCY",),
    "publish_interval_minutes": ("CHRONOSCAST_PUBLISH_INTERVAL_MINUTES",),
    "calendar_entities": ("CHRONOSCAST_CALENDAR_ENTITIES",),
    "inference_backend": ("CHRONOSCAST_INFERENCE_BACKEND",),
    "onnx_model_path": ("CHRONOSCAST_ONNX_MODEL_PATH",),
    "onnx_quantization": ("CHRONOSCAST_ONNX_QUANTIZATION",),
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


def _load_persisted_settings(data_dir: Path) -> dict[str, Any]:
    path = data_dir / "settings.json"
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def save_settings(settings: Settings) -> Path:
    """Persist runtime settings to data_dir / 'settings.json', rejecting port 8787."""
    if settings.port == 8787:
        raise ValueError("Port 8787 is reserved and not allowed; use 8790.")
    data_dir = Path(settings.data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    target = data_dir / "settings.json"
    payload = settings.model_dump(mode="json")
    target.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return target


def load_settings() -> Settings:
    """Build Settings from config file, persisted settings.json, and environment variables."""
    values: dict[str, Any] = _load_config_file()
    raw_data_dir = os.environ.get("CHRONOSCAST_DATA_DIR") or values.get("data_dir") or "data"
    persisted = _load_persisted_settings(Path(raw_data_dir))
    values.update(persisted)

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
    """Return process settings, reading persisted settings.json and CHRONOSCAST_* env vars."""
    _ = refresh
    return load_settings()
