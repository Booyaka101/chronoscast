"""Config flow for the ChronosCast Home Assistant integration."""

from __future__ import annotations

from typing import Any

import voluptuous as vol
from homeassistant.config_entries import ConfigEntry, ConfigFlow, ConfigFlowResult, OptionsFlow
from homeassistant.core import callback

from . import (
    CONF_BATTERY_CAPACITY_KWH,
    CONF_ENABLE_MPC,
    CONF_ENTITY_ID,
    CONF_PV_ENTITY_ID,
    CONF_SCAN_INTERVAL_MINUTES,
    CONF_STEP_MINUTES,
    CONF_TARIFF_PER_KWH,
    CONF_TARIFF_PROFILE,
    CONF_TIMEZONE,
    CONF_WORKER_URL,
    DEFAULT_BATTERY_CAPACITY_KWH,
    DEFAULT_ENABLE_MPC,
    DEFAULT_ENTITY_ID,
    DEFAULT_PV_ENTITY_ID,
    DEFAULT_SCAN_INTERVAL_MINUTES,
    DEFAULT_STEP_MINUTES,
    DEFAULT_TARIFF_PER_KWH,
    DEFAULT_TARIFF_PROFILE,
    DEFAULT_TIMEZONE,
    DEFAULT_WORKER_URL,
    DOMAIN,
    VALID_STEP_MINUTES,
    VALID_TARIFF_PROFILES,
)


def _clean_user_input(user_input: dict[str, Any]) -> dict[str, Any]:
    return {
        **user_input,
        CONF_WORKER_URL: user_input[CONF_WORKER_URL].strip().rstrip("/"),
        CONF_ENTITY_ID: user_input[CONF_ENTITY_ID].strip(),
        CONF_PV_ENTITY_ID: user_input.get(CONF_PV_ENTITY_ID, "").strip(),
        CONF_TIMEZONE: str(user_input.get(CONF_TIMEZONE, DEFAULT_TIMEZONE)).strip() or DEFAULT_TIMEZONE,
    }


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
            vol.Optional(
                CONF_STEP_MINUTES,
                default=cfg.get(CONF_STEP_MINUTES, DEFAULT_STEP_MINUTES),
            ): vol.All(vol.Coerce(int), vol.In(list(VALID_STEP_MINUTES))),
            vol.Optional(
                CONF_TARIFF_PROFILE,
                default=cfg.get(CONF_TARIFF_PROFILE, DEFAULT_TARIFF_PROFILE),
            ): vol.In(list(VALID_TARIFF_PROFILES)),
            vol.Optional(
                CONF_TIMEZONE,
                default=cfg.get(CONF_TIMEZONE, DEFAULT_TIMEZONE),
            ): str,
            vol.Optional(
                CONF_ENABLE_MPC,
                default=cfg.get(CONF_ENABLE_MPC, DEFAULT_ENABLE_MPC),
            ): bool,
            vol.Optional(
                CONF_BATTERY_CAPACITY_KWH,
                default=cfg.get(CONF_BATTERY_CAPACITY_KWH, DEFAULT_BATTERY_CAPACITY_KWH),
            ): vol.All(vol.Coerce(float), vol.Range(min=0.0, max=500.0)),
        }
    )


class ChronosCastConfigFlow(ConfigFlow, domain=DOMAIN):
    """Handle a config flow for ChronosCast."""

    VERSION = 1

    async def async_step_user(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Handle the initial configuration step."""
        errors: dict[str, str] = {}
        if user_input is not None:
            cleaned = _clean_user_input(user_input)
            worker_url = cleaned[CONF_WORKER_URL]
            if not worker_url.startswith(("http://", "https://")):
                errors[CONF_WORKER_URL] = "invalid_url"
            else:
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
        config_entry: ConfigEntry,
    ) -> OptionsFlow:
        """Return the options flow handler."""
        return ChronosCastOptionsFlow()


class ChronosCastOptionsFlow(OptionsFlow):
    """Handle ChronosCast options updates."""

    async def async_step_init(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Manage ChronosCast options."""
        if user_input is not None:
            return self.async_create_entry(title="", data=_clean_user_input(user_input))

        current = {**self.config_entry.data, **self.config_entry.options}
        return self.async_show_form(
            step_id="init",
            data_schema=_build_schema(current),
        )
