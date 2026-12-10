"""Config flow for the ChronosCast Home Assistant integration."""

from __future__ import annotations

from typing import Any

import voluptuous as vol
from homeassistant import config_entries
from homeassistant.core import callback
from homeassistant.data_entry_flow import FlowResult

from . import (
    CONF_ENTITY_ID,
    CONF_PV_ENTITY_ID,
    CONF_SCAN_INTERVAL_MINUTES,
    CONF_TARIFF_PER_KWH,
    CONF_WORKER_URL,
    DEFAULT_ENTITY_ID,
    DEFAULT_PV_ENTITY_ID,
    DEFAULT_SCAN_INTERVAL_MINUTES,
    DEFAULT_TARIFF_PER_KWH,
    DEFAULT_WORKER_URL,
    DOMAIN,
)


def _build_schema(defaults: dict[str, Any] | None = None) -> vol.Schema:
    cfg = defaults or {}
    return vol.Schema(
        {
            vol.Required(
                CONF_WORKER_URL,
                default=cfg.get(CONF_WORKER_URL, DEFAULT_WORKER_URL),
            ): str,
            vol.Required(
                CONF_ENTITY_ID,
                default=cfg.get(CONF_ENTITY_ID, DEFAULT_ENTITY_ID),
            ): str,
            vol.Optional(
                CONF_PV_ENTITY_ID,
                default=cfg.get(CONF_PV_ENTITY_ID, DEFAULT_PV_ENTITY_ID),
            ): str,
            vol.Required(
                CONF_TARIFF_PER_KWH,
                default=cfg.get(CONF_TARIFF_PER_KWH, DEFAULT_TARIFF_PER_KWH),
            ): vol.Coerce(float),
            vol.Required(
                CONF_SCAN_INTERVAL_MINUTES,
                default=cfg.get(CONF_SCAN_INTERVAL_MINUTES, DEFAULT_SCAN_INTERVAL_MINUTES),
            ): vol.All(vol.Coerce(int), vol.Range(min=5, max=1440)),
        }
    )


class ChronosCastConfigFlow(config_entries.ConfigFlow, domain=DOMAIN):
    """Handle a config flow for ChronosCast."""

    VERSION = 1

    async def async_step_user(
        self, user_input: dict[str, Any] | None = None
    ) -> FlowResult:
        """Handle the initial configuration step."""
        errors: dict[str, str] = {}
        if user_input is not None:
            worker_url = user_input[CONF_WORKER_URL].strip().rstrip("/")
            if not worker_url.startswith(("http://", "https://")):
                errors[CONF_WORKER_URL] = "invalid_url"
            else:
                cleaned = {
                    **user_input,
                    CONF_WORKER_URL: worker_url,
                    CONF_ENTITY_ID: user_input[CONF_ENTITY_ID].strip(),
                    CONF_PV_ENTITY_ID: user_input.get(CONF_PV_ENTITY_ID, "").strip(),
                }
                await self.async_set_unique_id(
                    f"{worker_url}::{cleaned[CONF_ENTITY_ID]}"
                )
                self._abort_if_unique_id_configured()
                return self.async_create_entry(
                    title=f"ChronosCast ({cleaned[CONF_ENTITY_ID]})",
                    data=cleaned,
                )

        return self.async_show_form(
            step_id="user",
            data_schema=_build_schema(user_input),
            errors=errors,
        )

    @staticmethod
    @callback
    def async_get_options_flow(
        config_entry: config_entries.ConfigEntry,
    ) -> config_entries.OptionsFlow:
        """Return the options flow handler."""
        return ChronosCastOptionsFlow(config_entry)


class ChronosCastOptionsFlow(config_entries.OptionsFlow):
    """Handle ChronosCast options updates."""

    def __init__(self, config_entry: config_entries.ConfigEntry) -> None:
        self._config_entry = config_entry

    async def async_step_init(
        self, user_input: dict[str, Any] | None = None
    ) -> FlowResult:
        """Manage ChronosCast options."""
        if user_input is not None:
            cleaned = {
                **user_input,
                CONF_WORKER_URL: user_input[CONF_WORKER_URL].strip().rstrip("/"),
                CONF_ENTITY_ID: user_input[CONF_ENTITY_ID].strip(),
                CONF_PV_ENTITY_ID: user_input.get(CONF_PV_ENTITY_ID, "").strip(),
            }
            return self.async_create_entry(title="", data=cleaned)

        current = {**self._config_entry.data, **self._config_entry.options}
        return self.async_show_form(
            step_id="init",
            data_schema=_build_schema(current),
        )
