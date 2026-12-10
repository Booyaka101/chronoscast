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

DEFAULT_WORKER_URL = "http://127.0.0.1:8790"
DEFAULT_ENTITY_ID = "sensor.home_power"
DEFAULT_PV_ENTITY_ID = "sensor.solar_power"
DEFAULT_TARIFF_PER_KWH = 0.28
DEFAULT_SCAN_INTERVAL_MINUTES = 30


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
        payload = {
            "entity_id": self.entity_id_target,
            "pv_entity_id": self.pv_entity_id or None,
            "horizon_hours": 48,
            "step_minutes": 60,
            "tariff_per_kwh": self.tariff_per_kwh,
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
