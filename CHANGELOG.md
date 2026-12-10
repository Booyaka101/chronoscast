# Changelog

All notable changes to ChronosCast are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/),
and this project adheres to [Semantic Versioning](https://semver.org/).

## [1.0.0] - 2026-12-10

### Added
- Local Amazon Chronos-3 (`chronos-forecasting>=3.0.0`) household load and solar PV forecasting with CUDA `bfloat16` (`amazon/chronos-3-base`), OOM step-down, and `amazon/chronos-3-tiny` CPU fallback.
- Zero-Bedrock `LocalTextTranslator` supporting multi-clause household scenarios (guests, EV charging, vacation, HVAC surges, outages), optional local Ollama tool calling, and disk-cached `ForecastTexts`.
- Home Assistant REST API, `home-assistant_v2.db` SQLite, and CSV/Parquet ingestion with messy meter hygiene (cumulative `kWh` counter resets, `W -> kW` scaling, glitch despiking, and gap resampling).
- Open-Meteo weather covariates (`temperature_2m`, `cloud_cover`, `shortwave_radiation`, `direct_normal_irradiance`), HA Calendar integration, and external PV pass-through for Solcast, RoofCast, and Forecast.Solar.
- Timezone-aware dynamic tariffs (`flat`, `tou_peak_offpeak`, `dynamic_spot`, `custom`), live HA tariff sensor extraction (Nord Pool, Octopus Agile, Amber Electric, Tibber), cheapest charge window finder, and flat-tariff solar surplus window finder.
- HAFO/HAEO sensor and EMHASS `/action/naive-mpc-optim` publishers, HACS custom integration (`custom_components/chronoscast`), and Home Assistant OS Add-on with Ingress (`chronoscast_addon/`).
- Chart-first 3-tab web dashboard (`Forecast`, `Accuracy`, `Integrations`) with light/dark themes, nested `p10-p90` / `p25-p75` fan bands, realized calibration auto-scoring, and on-demand Chronos-3 backtesting.
