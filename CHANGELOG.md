# Changelog

All notable changes to ChronosCast are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/),
and this project adheres to [Semantic Versioning](https://semver.org/).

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
