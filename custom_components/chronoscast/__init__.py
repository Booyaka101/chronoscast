"""ChronosCast custom integration for Home Assistant."""

from __future__ import annotations

from datetime import timedelta
import logging
from typing import Any

from aiohttp import ClientError, ClientTimeout
from homeassistant.config_entries import ConfigEntry
from homeassistant.const import Platform
from homeassistant.core import HomeAssistant
from homeassistant.helpers.aiohttp_client import async_get_clientsession
from homeassistant.helpers.update_coordinator import (
    DataUpdateCoordinator,
    UpdateFailed,
)

_LOGGER = logging.getLogger(__name__)

DOMAIN = "chronoscast"
PLATFORMS: list[Platform] = [Platform.SENSOR]

CONF_WORKER_URL = "worker_url"
CONF_ENTITY_ID = "entity_id"
CONF_PV_ENTITY_ID = "pv_entity_id"
CONF_TARIFF_PER_KWH = "tariff_per_kwh"
CONF_SCAN_INTERVAL_MINUTES = "scan_interval_minutes"
CONF_STEP_MINUTES = "step_minutes"
CONF_TARIFF_PROFILE = "tariff_profile"
CONF_TIMEZONE = "timezone"
CONF_ENABLE_MPC = "enable_mpc"
CONF_BATTERY_CAPACITY_KWH = "battery_capacity_kwh"

DEFAULT_WORKER_URL = "http://127.0.0.1:8790"
DEFAULT_ENTITY_ID = "sensor.home_power"
DEFAULT_PV_ENTITY_ID = "sensor.solar_power"
DEFAULT_TARIFF_PER_KWH = 0.28
DEFAULT_SCAN_INTERVAL_MINUTES = 30
DEFAULT_STEP_MINUTES = 60
DEFAULT_TARIFF_PROFILE = "tou_peak_offpeak"
DEFAULT_TIMEZONE = "UTC"
DEFAULT_ENABLE_MPC = False
DEFAULT_BATTERY_CAPACITY_KWH = 13.5

VALID_STEP_MINUTES = (15, 30, 60)
VALID_TARIFF_PROFILES = ("flat", "tou_peak_offpeak", "dynamic_spot", "custom")


class ChronosCastCoordinator(DataUpdateCoordinator[dict[str, Any]]):
    """Coordinator that polls the local ChronosCast worker API."""

    def __init__(self, hass: HomeAssistant, entry: ConfigEntry) -> None:
        self.entry = entry
        cfg = {**entry.data, **entry.options}
        self.worker_url: str = cfg.get(CONF_WORKER_URL, DEFAULT_WORKER_URL).rstrip("/")
        self.entity_id_target: str = cfg.get(CONF_ENTITY_ID, DEFAULT_ENTITY_ID)
        self.pv_entity_id: str = cfg.get(CONF_PV_ENTITY_ID, DEFAULT_PV_ENTITY_ID)
        self.tariff_per_kwh: float = float(
            cfg.get(CONF_TARIFF_PER_KWH, DEFAULT_TARIFF_PER_KWH)
        )
        raw_step = cfg.get(CONF_STEP_MINUTES, DEFAULT_STEP_MINUTES)
        try:
            parsed_step = int(raw_step)
        except (TypeError, ValueError):
            parsed_step = DEFAULT_STEP_MINUTES
        self.step_minutes: int = (
            parsed_step if parsed_step in VALID_STEP_MINUTES else DEFAULT_STEP_MINUTES
        )
        raw_profile = str(cfg.get(CONF_TARIFF_PROFILE, DEFAULT_TARIFF_PROFILE)).strip()
        self.tariff_profile: str = (
            raw_profile if raw_profile in VALID_TARIFF_PROFILES else DEFAULT_TARIFF_PROFILE
        )
        self.timezone: str = str(cfg.get(CONF_TIMEZONE, DEFAULT_TIMEZONE)).strip() or DEFAULT_TIMEZONE
        self.enable_mpc: bool = bool(cfg.get(CONF_ENABLE_MPC, DEFAULT_ENABLE_MPC))
        self.battery_capacity_kwh: float = max(
            0.0, float(cfg.get(CONF_BATTERY_CAPACITY_KWH, DEFAULT_BATTERY_CAPACITY_KWH))
        )
        scan_minutes = int(
            cfg.get(CONF_SCAN_INTERVAL_MINUTES, DEFAULT_SCAN_INTERVAL_MINUTES)
        )

        super().__init__(
            hass,
            _LOGGER,
            config_entry=entry,
            name=f"{DOMAIN}_{self.entity_id_target}",
            update_interval=timedelta(minutes=scan_minutes),
        )

    async def _async_update_data(self) -> dict[str, Any]:
        """Fetch the latest load and solar forecast from the ChronosCast worker."""
        session = async_get_clientsession(self.hass)
        payload: dict[str, Any] = {
            "entity_id": self.entity_id_target,
            "pv_entity_id": self.pv_entity_id or None,
            "horizon_hours": 48,
            "step_minutes": self.step_minutes,
            "tariff_per_kwh": self.tariff_per_kwh,
            "tariff_profile": self.tariff_profile,
            "timezone": self.timezone,
        }
        if self.enable_mpc:
            payload["mpc_config"] = {
                "battery_capacity_kwh": self.battery_capacity_kwh,
            }
        url = f"{self.worker_url}/api/forecast"
        try:
            async with session.post(
                url, json=payload, timeout=ClientTimeout(total=120)
            ) as resp:
                if resp.status >= 400:
                    body = await resp.text()
                    raise UpdateFailed(
                        f"ChronosCast worker returned HTTP {resp.status}: {body[:200]}"
                    )
                return await resp.json()
        except (ClientError, TimeoutError) as err:
            raise UpdateFailed(f"Failed to contact ChronosCast at {url}: {err}") from err


async def async_setup_entry(hass: HomeAssistant, entry: ConfigEntry) -> bool:
    """Set up ChronosCast from a config entry."""
    coordinator = ChronosCastCoordinator(hass, entry)
    await coordinator.async_config_entry_first_refresh()

    hass.data.setdefault(DOMAIN, {})[entry.entry_id] = coordinator
    await hass.config_entries.async_forward_entry_setups(entry, PLATFORMS)
    entry.async_on_unload(entry.add_update_listener(_async_reload_entry))
    return True


async def _async_reload_entry(hass: HomeAssistant, entry: ConfigEntry) -> None:
    """Reload config entry when options change."""
    await hass.config_entries.async_reload(entry.entry_id)


async def async_unload_entry(hass: HomeAssistant, entry: ConfigEntry) -> bool:
    """Unload a ChronosCast config entry."""
    unload_ok = await hass.config_entries.async_unload_platforms(entry, PLATFORMS)
    if unload_ok:
        hass.data.get(DOMAIN, {}).pop(entry.entry_id, None)
    return unload_ok
