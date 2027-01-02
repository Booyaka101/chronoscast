# Changelog

All notable changes to ChronosCast are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/),
and this project adheres to [Semantic Versioning](https://semver.org/).

## [1.3.0] - 2027-01-02

### Changed
- Upgraded the web dashboard (`static/index.html`, `styles.css`, `app.js`) to Booyaka Design System v3 with Shell C 228px sidebar navigation, 56px page head, Pure Paper Light / Crisp Obsidian Dark themes, Signal Terracotta accent, and v3 semantic chart tokens (`--steel`, `--forest`, `--ochre`, `--crimson`).
- Switched theme persistence to `booyaka:theme` with pre-paint initialization, cross-tab `storage` sync, and same-origin `postMessage` sync.

### Added
- Live sidebar run metadata (`entity`, `model`, `tz`) and dynamic section badges (horizon, `MILP`/`Solved`, calibration skill, row count).
- Accuracy coverage ring gauge (`#cal-cov-ring`), keyboard shortcuts popover (`?`), and keyboard bindings (`Ctrl+Enter`, `/`, `?`, `Esc`).

### Fixed
- Collapse `.app-shell` to `grid-template-columns: 1fr` in `?embed=1` mode so hiding the sidebar gives the dashboard full viewport width.
- Scope `1100px` breakpoint border overrides to `.cal-metrics > .cal-stat` and `.mpc-metrics > .cal-stat` so the 5-card Optimizer KPI strip wraps cleanly to 3+2.

## [1.2.0] - 2027-01-01

### Added
- Interactive `Optimizer` (MPC) 4th dashboard tab (`static/index.html`, `app.js`, `styles.css`) calling relative `api/optimize/mpc` and `api/publish/mpc` (HA Ingress safe) with battery, EV charging deadline, and deferrable load controls, 5 KPI cards, non-overlapping inline SVG SoC and dispatch chart, HA/MQTT/EMHASS payload tabs, stale-schedule reset on forecast change, and clean disabled state with install hint when `health.mpc_available` is false.
- `POST /api/publish/mpc` endpoint (`models.py`, `server.py`) backed by a shared `_publish_ha_sensor` helper to publish `build_ha_mpc_sensor_payload()` to Home Assistant.
- CLI flags `--mpc-config` and `--inference-backend {torch,onnx_int8}` on `chronoscast forecast` and `publish`, `--output mpc` on `forecast` (exiting 2 cleanly when SciPy or ONNX is unavailable), and MPC sensor publishing on `publish`.
- HACS optional config/options fields (`step_minutes`, `tariff_profile`, `timezone`, `enable_mpc`, `battery_capacity_kwh`) with matching `strings.json`/`translations/en.json` and `ChronosCastMpcScheduleSensor` in `custom_components/chronoscast/sensor.py`.
- HAOS add-on `inference_backend`, `onnx_model_path`, and `onnx_quantization` options in `chronoscast_addon/config.yaml`, `run.sh`, and `DOCS.md`.

### Fixed
- Forward `load_cost_forecast` and `prod_price_forecast` in `POST /api/publish/emhass`, and optional `tariff_summary` and `mpc_schedule` in `POST /api/publish/hafo`, while updating dashboard `publishEmhass` and `publishHafo` to send full payloads.
- Read `forecast_runs.step_minutes` in `CalibrationStore.auto_score_pending_runs` (with median forecast timestamp diff fallback snapped to `{15, 30, 60}`, default `60`) and pass `step_minutes` through `_build_ha_actuals_fetcher` to both `load_ha_sqlite` and `load_ha_rest` instead of hardcoding `60`. Legacy 3-arg fetchers remain supported via signature inspection.

## [1.1.0] - 2026-12-21

### Added
- Built-in HiGHS/SciPy chance-constrained MILP battery, EV deadline, and heat-pump/deferrable load MPC optimizer (`src/chronoscast/optimizer.py`) over calibrated `p10`/`p50`/`p90` quantiles with strict binary charge/discharge and grid import/export exclusivity, optional `chronoscast[mpc]` dependency degradation (HTTP `503` when SciPy is absent), opt-in `ForecastRequest.mpc_config` / `ForecastResponse.mpc_schedule`, dedicated `POST /api/optimize/mpc` endpoint, and Home Assistant sensor, MQTT + Discovery, and EMHASS schedule exporters (`publishers.py`).
- Opt-in quantized ONNX/INT8 lightweight backend adapter hook (`OnnxQuantizedPipelineAdapter`, `OnnxQuantizedTextEncoder`, `create_onnx_session`, `LocalTextTranslator.from_onnx`) in `forecaster.py` and `translator.py` with lazy optional `chronoscast[onnx]` dependency import, injectable mock/session support, deterministic hashing tokenization, optional ONNX text embedding steering or deterministic statement-hint fallback, and edge footprint diagnostics.

## [1.0.0] - 2026-12-10

### Added
- Local Amazon Chronos-3 (`chronos-forecasting>=3.0.0`) household load and solar PV forecasting with CUDA `bfloat16` (`amazon/chronos-3-base`), OOM step-down, and `amazon/chronos-3-tiny` CPU fallback.
- Zero-Bedrock `LocalTextTranslator` supporting multi-clause household scenarios (guests, EV charging, vacation, HVAC surges, outages), optional local Ollama tool calling, and disk-cached `ForecastTexts`.
- Home Assistant REST API, `home-assistant_v2.db` SQLite, and CSV/Parquet ingestion with messy meter hygiene (cumulative `kWh` counter resets, `W -> kW` scaling, glitch despiking, and gap resampling).
- Open-Meteo weather covariates (`temperature_2m`, `cloud_cover`, `shortwave_radiation`, `direct_normal_irradiance`), HA Calendar integration, and external PV pass-through for Solcast, RoofCast, and Forecast.Solar.
- Timezone-aware dynamic tariffs (`flat`, `tou_peak_offpeak`, `dynamic_spot`, `custom`), live HA tariff sensor extraction (Nord Pool, Octopus Agile, Amber Electric, Tibber), cheapest charge window finder, and flat-tariff solar surplus window finder.
- HAFO/HAEO sensor and EMHASS `/action/naive-mpc-optim` publishers, HACS custom integration (`custom_components/chronoscast`), and Home Assistant OS Add-on with Ingress (`chronoscast_addon/`).
- Chart-first 3-tab web dashboard (`Forecast`, `Accuracy`, `Integrations`) with light/dark themes, nested `p10-p90` / `p25-p75` fan bands, realized calibration auto-scoring, and on-demand Chronos-3 backtesting.
