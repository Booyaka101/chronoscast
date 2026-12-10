"""Sensor platform for ChronosCast HAFO/HAEO-compatible load and solar forecasts."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from homeassistant.components.sensor import (
    SensorDeviceClass,
    SensorEntity,
    SensorStateClass,
)
from homeassistant.config_entries import ConfigEntry
from homeassistant.const import UnitOfPower
from homeassistant.core import HomeAssistant
from homeassistant.helpers.entity_platform import AddEntitiesCallback
from homeassistant.helpers.update_coordinator import CoordinatorEntity

from . import ChronosCastCoordinator, DOMAIN

DEFAULT_ATTRIBUTION = "Weather data by Open-Meteo.com (CC BY 4.0)"


async def async_setup_entry(
    hass: HomeAssistant,
    entry: ConfigEntry,
    async_add_entities: AddEntitiesCallback,
) -> None:
    """Set up ChronosCast forecast sensors from a config entry."""
    coordinator: ChronosCastCoordinator = hass.data[DOMAIN][entry.entry_id]
    entities: list[SensorEntity] = [ChronosCastLoadForecastSensor(coordinator, entry)]
    if coordinator.pv_entity_id:
        entities.append(ChronosCastSolarForecastSensor(coordinator, entry))
    async_add_entities(entities)


class _BaseChronosCastForecastSensor(
    CoordinatorEntity[ChronosCastCoordinator], SensorEntity
):
    """Shared behavior for HAFO/HAEO-compatible ChronosCast forecast sensors."""

    _attr_device_class = SensorDeviceClass.POWER
    _attr_state_class = SensorStateClass.MEASUREMENT
    _attr_native_unit_of_measurement = UnitOfPower.KILO_WATT
    _attr_has_entity_name = True

    def __init__(
        self,
        coordinator: ChronosCastCoordinator,
        entry: ConfigEntry,
        suffix: str,
        name: str,
    ) -> None:
        super().__init__(coordinator)
        self._attr_unique_id = f"{entry.entry_id}_{suffix}"
        self._attr_name = name

    def _attribution(self) -> str:
        data = self.coordinator.data or {}
        weather = data.get("weather") or {}
        return str(weather.get("attribution") or DEFAULT_ATTRIBUTION)

    def _series_to_hafo_attributes(
        self,
        source_entity: str,
        points: list[dict[str, Any]],
        last_update: str | None = None,
    ) -> dict[str, Any]:
        forecast_items = [
            {"time": p["time"], "value": round(float(p["p50"]), 4)} for p in points
        ]
        p10_values = [
            {"time": p["time"], "value": round(float(p["p10"]), 4)} for p in points
        ]
        p25_values = [
            {
                "time": p["time"],
                "value": round(
                    float(
                        p["p25"]
                        if p.get("p25") is not None
                        else (float(p["p10"]) + float(p["p50"])) / 2.0
                    ),
                    4,
                ),
            }
            for p in points
        ]
        p75_values = [
            {
                "time": p["time"],
                "value": round(
                    float(
                        p["p75"]
                        if p.get("p75") is not None
                        else (float(p["p50"]) + float(p["p90"])) / 2.0
                    ),
                    4,
                ),
            }
            for p in points
        ]
        p90_values = [
            {"time": p["time"], "value": round(float(p["p90"]), 4)} for p in points
        ]
        updated = last_update or datetime.now(timezone.utc).isoformat()
        return {
            "source_entity": source_entity,
            "last_forecast_update": updated,
            "forecast": forecast_items,
            "p10": p10_values,
            "p25": p25_values,
            "p75": p75_values,
            "p90": p90_values,
            "attribution": self._attribution(),
        }


class ChronosCastLoadForecastSensor(_BaseChronosCastForecastSensor):
    """Household load forecast sensor compatible with HAFO and HAEO."""

    def __init__(
        self, coordinator: ChronosCastCoordinator, entry: ConfigEntry
    ) -> None:
        super().__init__(
            coordinator,
            entry,
            suffix="load_forecast",
            name="ChronosCast Load Forecast",
        )

    @property
    def native_value(self) -> float | None:
        data = self.coordinator.data or {}
        hafo = data.get("hafo_payload") or {}
        if "state" in hafo and hafo["state"] is not None:
            return round(float(hafo["state"]), 4)
        steered = data.get("steered") or []
        if not steered:
            return None
        return round(float(steered[0]["p50"]), 4)

    @property
    def extra_state_attributes(self) -> dict[str, Any]:
        data = self.coordinator.data or {}
        hafo = data.get("hafo_payload") or {}
        attrs = dict(hafo.get("attributes") or {})
        points = data.get("steered") or []
        if {"source_entity", "last_forecast_update", "forecast", "p10", "p90"} <= attrs.keys():
            attrs.setdefault("attribution", self._attribution())
            if "p25" not in attrs or "p75" not in attrs:
                fallback = self._series_to_hafo_attributes(
                    source_entity=self.coordinator.entity_id_target,
                    points=points,
                    last_update=attrs.get("last_forecast_update"),
                )
                attrs.setdefault("p25", fallback["p25"])
                attrs.setdefault("p75", fallback["p75"])
        else:
            attrs = self._series_to_hafo_attributes(
                source_entity=self.coordinator.entity_id_target,
                points=points,
            )

        tariff = data.get("tariff") or attrs.get("tariff_summary")
        if isinstance(tariff, dict):
            attrs["current_rate"] = tariff.get("current_rate")
            attrs["current_tier"] = tariff.get("current_tier")
            attrs["plunge_pricing"] = tariff.get("plunge_pricing")
            cheap_window = tariff.get("next_cheap_window")
            if isinstance(cheap_window, dict):
                attrs["next_cheap_window"] = cheap_window
                attrs["cheapest_charge_window_start"] = cheap_window.get("start_time")
                attrs["cheapest_charge_window_end"] = cheap_window.get("end_time")
                attrs["cheapest_charge_window_avg_rate"] = cheap_window.get("avg_rate")
                attrs["cheapest_charge_window_estimated_cost"] = cheap_window.get(
                    "estimated_cost"
                )
        return attrs


class ChronosCastSolarForecastSensor(_BaseChronosCastForecastSensor):
    """Solar PV generation forecast sensor compatible with HAFO and HAEO."""

    def __init__(
        self, coordinator: ChronosCastCoordinator, entry: ConfigEntry
    ) -> None:
        super().__init__(
            coordinator,
            entry,
            suffix="solar_forecast",
            name="ChronosCast Solar Forecast",
        )

    @property
    def native_value(self) -> float | None:
        data = self.coordinator.data or {}
        pv_points = data.get("pv_forecast") or []
        if not pv_points:
            return None
        return round(float(pv_points[0]["p50"]), 4)

    @property
    def extra_state_attributes(self) -> dict[str, Any]:
        data = self.coordinator.data or {}
        pv_points = data.get("pv_forecast") or []
        hafo_attrs = (data.get("hafo_payload") or {}).get("attributes") or {}
        return self._series_to_hafo_attributes(
            source_entity=self.coordinator.pv_entity_id,
            points=pv_points,
            last_update=hafo_attrs.get("last_forecast_update"),
        )
