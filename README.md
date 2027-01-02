<picture>
  <source media="(prefers-color-scheme: dark)" srcset=".github/assets/banner-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset=".github/assets/banner-light.svg" />
  <img alt="ChronosCast: Local Chronos-3 load, solar, and tariff forecaster for Home Assistant, HAFO, and EMHASS." src=".github/assets/banner-light.svg" width="100%" />
</picture>

<p align="center">
  <a href="#quick-start"><picture><source media="(prefers-color-scheme: dark)" srcset=".github/assets/btn-1-dark.svg" /><source media="(prefers-color-scheme: light)" srcset=".github/assets/btn-1-light.svg" /><img alt="Quick Start" src=".github/assets/btn-1-light.svg" height="34" /></picture></a>&nbsp;&nbsp;
  <a href="#architecture"><picture><source media="(prefers-color-scheme: dark)" srcset=".github/assets/btn-2-dark.svg" /><source media="(prefers-color-scheme: light)" srcset=".github/assets/btn-2-light.svg" /><img alt="Architecture" src=".github/assets/btn-2-light.svg" height="34" /></picture></a>&nbsp;&nbsp;
  <a href="https://github.com/Booyaka101/chronoscast/releases/tag/v1.3.0"><picture><source media="(prefers-color-scheme: dark)" srcset=".github/assets/btn-3-dark.svg" /><source media="(prefers-color-scheme: light)" srcset=".github/assets/btn-3-light.svg" /><img alt="Release v1.3.0" src=".github/assets/btn-3-light.svg" height="34" /></picture></a>
</p>

<p align="center">
  <a href=".github/workflows/ci.yml"><img alt="CI" src="https://img.shields.io/github/actions/workflow/status/Booyaka101/chronoscast/ci.yml?branch=main&style=flat-square&label=CI&labelColor=181816&color=1f6f4a" /></a>
  <a href="https://github.com/Booyaka101/chronoscast/releases/tag/v1.3.0"><img alt="Release v1.3.0" src="https://img.shields.io/badge/release-v1.3.0-c24d2c?style=flat-square&labelColor=181816" /></a>
  <a href="pyproject.toml"><img alt="Python 3.11+" src="https://img.shields.io/badge/python-3.11%2B-5c5a54?style=flat-square&labelColor=181816" /></a>
  <a href="hacs.json"><img alt="Home Assistant 2024.11+" src="https://img.shields.io/badge/home%20assistant-2024.11%2B-1f6f4a?style=flat-square&labelColor=181816" /></a>
  <a href="LICENSE"><img alt="Apache-2.0 License" src="https://img.shields.io/badge/license-Apache--2.0-5c5a54?style=flat-square&labelColor=181816" /></a>
</p>

<p align="center">
  <a href="#quick-start">Quick Start</a>&nbsp;&middot;&nbsp;
  <a href="#architecture">Architecture</a>&nbsp;&middot;&nbsp;
  <a href="#telemetry">Telemetry</a>&nbsp;&middot;&nbsp;
  <a href="#reference">Reference</a>&nbsp;&middot;&nbsp;
  <a href="#attribution">Attribution</a>
</p>

ChronosCast is a local, text-steered household electrical load, solar PV, and tariff forecaster for Home Assistant, HAFO/HAEO, and EMHASS, built on Amazon Chronos-3. It pairs zero-shot probabilistic forecasting with Open-Meteo weather covariates, tariff-aware net bill optimization, a built-in HiGHS MILP MPC optimizer, and plain-English scenario steering on your own machine.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset=".github/assets/demo-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset=".github/assets/demo-light.svg" />
  <img alt="ChronosCast terminal replay showing server launch and EMHASS forecast output" src=".github/assets/demo-light.svg" width="100%" />
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset=".github/assets/divider-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset=".github/assets/divider-light.svg" />
  <img alt="" src=".github/assets/divider-light.svg" width="100%" />
</picture>

## Quick Start

### Windows (Local `.venv`)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
.\start-windows.ps1
```

The server and web dashboard listen on `http://127.0.0.1:8790` (port `8787` is reserved and rejected by design).

### Docker Compose

```bash
# NVIDIA GPU (default CUDA mode)
docker compose up --build

# CPU-only / non-GPU host (amazon/chronos-3-tiny, float32)
docker compose -f docker-compose.cpu.yml up --build
```

`docker-compose.yml` reserves 1 NVIDIA GPU, exposes `8790:8790`, and persists caches, uploaded CSVs, settings, and calibration history in `./data:/app/data`. `docker-compose.cpu.yml` builds `Dockerfile.cpu` (installing CPU PyTorch from `https://download.pytorch.org/whl/cpu`), sets `CHRONOSCAST_DEVICE=cpu` and `CHRONOSCAST_MODEL=amazon/chronos-3-tiny`, exposes `8790:8790`, and mounts `./data:/app/data` with zero NVIDIA GPU reservation.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset=".github/assets/divider-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset=".github/assets/divider-light.svg" />
  <img alt="" src=".github/assets/divider-light.svg" width="100%" />
</picture>

## Architecture

<picture>
  <source media="(prefers-color-scheme: dark)" srcset=".github/assets/pipeline-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset=".github/assets/pipeline-light.svg" />
  <img alt="ChronosCast five-stage pipeline: Ingest, Context, Chronos-3, Optimize, Publish" src=".github/assets/pipeline-light.svg" width="100%" />
</picture>

- **CUDA + CPU Fallback**: Configured for `amazon/chronos-3-base` (`bfloat16`) on NVIDIA GPUs such as an RTX 4090 (~2.0 GB peak VRAM including the `Qwen/Qwen3-Embedding-0.6B` text encoder). Supports `amazon/chronos-3-small`, `amazon/chronos-3-mini`, and `amazon/chronos-3-tiny`, automatically falling back to `amazon/chronos-3-tiny` on CPU (`float32`) if CUDA is unavailable or OOM occurs.
- **Zero-Bedrock `LocalTextTranslator`**: Implements `chronos.chronos3.text.Translator` locally with zero AWS Bedrock dependency. A deterministic rule parser splits multi-clause household events (guests, EV charging, vacations, heat-pump schedules, and Home Assistant calendar events) into validated `ForecastTexts` windows, optionally backed by a local Ollama endpoint, with disk JSON caching.
- **Built-in HiGHS MILP MPC Optimizer**: Schedules home batteries, EV charging deadlines, and binary or continuous heat-pump/deferrable loads over calibrated `p10`/`p50`/`p90` quantiles with optional `chronoscast[mpc]` dependency (`pip install "chronoscast[mpc]"`).
- **Gap and DST Safe Ingestion**: Reads Home Assistant `home-assistant_v2.db` SQLite (`states_meta` + `states`), Home Assistant REST history, or uploaded CSV/Parquet files (including standard `timestamp,value` and Home Assistant `entity_id,state,last_changed` exports). Short gaps up to 2 hours are forward-filled and longer gaps are smoothly interpolated before converting all timestamps to timezone-naive UTC for `chronos` compatibility. Output timestamps use explicit `+00:00` UTC offsets.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset=".github/assets/divider-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset=".github/assets/divider-light.svg" />
  <img alt="" src=".github/assets/divider-light.svg" width="100%" />
</picture>

## Telemetry

<picture>
  <source media="(prefers-color-scheme: dark)" srcset=".github/assets/metrics-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset=".github/assets/metrics-light.svg" />
  <img alt="ChronosCast measured latency and memory across CUDA and CPU" src=".github/assets/metrics-light.svg" width="100%" />
</picture>

ChronosCast runs on both NVIDIA GPUs and CPU-only hosts without code changes:

| Hardware Tier | Recommended Model | Memory / VRAM | Typical 48h Latency | Notes |
| --- | --- | --- | --- | --- |
| RTX 4090 / 4 GB+ NVIDIA GPU | `amazon/chronos-3-base` (`bfloat16`) | ~930 MB VRAM unsteered / ~2.07 GB with `Qwen3-Embedding-0.6B` text steering | ~1.1s unsteered / ~3.6s steered | Default CUDA mode via `docker-compose.yml` |
| CPU-only mini-PC / NAS / laptop | `amazon/chronos-3-tiny` (`float32`) | ~1.0 GB RAM unsteered / ~2.4 GB steered | ~0.46s unsteered / ~4.8s steered | Use `Dockerfile.cpu` and `docker-compose.cpu.yml` (`CHRONOSCAST_DEVICE=cpu`) |
| Raspberry Pi (ARM64) | `amazon/chronos-3-tiny` (`float32`) | Unsteered `tiny` fits cleanly; text steering needs ~2.4 GB RAM for `Qwen3-Embedding-0.6B` | ~1-3s unsteered | Recommend 4 GB+ RAM model (Pi 4 / Pi 5) when enabling text steering |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset=".github/assets/divider-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset=".github/assets/divider-light.svg" />
  <img alt="" src=".github/assets/divider-light.svg" width="100%" />
</picture>

## Reference

<details><summary><strong>Why ChronosCast</strong></summary>

Existing Home Assistant energy forecasting tools leave gaps when household schedules change, tariffs vary dynamically, or sensor histories have missing intervals:

- **HAFO (`historical_shift`)**: Shifts prior weeks forward by calendar offset. It ignores weather forecasts and cannot react to planned one-off events like weekend guests or overnight EV charging.
- **EMHASS `mlforecaster`**: Trains per-entity tabular models that are sensitive to gaps and short histories, often failing during `lags_opt` hyperparameter search when sensors drop to `unavailable` or `unknown`.
- **RoofCast**: Targets rooftop solar PV production only, without household demand curves, probabilistic cost bands, or scenario conditioning.
- **`psweens/ml-forecast-lab`**: Uses earlier Chronos-Bolt checkpoints without Chronos-3 text steering, local what-if scenario parsing, or native HAFO/HAEO and EMHASS publishers.

</details>

<details><summary><strong>Release Highlights (v1.3.0, v1.2.0, v1.1.0 &amp; v1.0.0)</strong></summary>

### What's New in v1.3.0

- **Booyaka Design System v3 Dashboard**: Rebuilt the web dashboard onto Shell C (228px sidebar navigation + 56px page head) with Pure Paper Light / Crisp Obsidian Dark themes, Signal Terracotta accent, v3 semantic chart tokens, and `booyaka:theme` persistence with pre-paint init and `storage`/`postMessage` sync.
- **Navigation Metadata, Gauge & Shortcuts**: Added live sidebar run metadata and section badges, Accuracy coverage ring gauge, keyboard shortcuts popover (`?`), and `Ctrl+Enter` / `/` / `?` / `Esc` shortcuts, plus embed-mode grid collapse and responsive `1100px` KPI border fixes.

### What's New in v1.2.0

- **MPC Optimizer UI, CLI & HACS Wiring**: Added the 4th top-level `Optimizer` dashboard tab (`view-mpc`) with battery, EV deadline, and deferrable load controls, KPI cards, inline SVG SoC/dispatch chart, and HA/MQTT/EMHASS payload tabs with `Push MPC Sensor to HA` (`POST /api/publish/mpc`). Added `--mpc-config`, `--inference-backend`, and `--output mpc` to the CLI, `step_minutes`/`tariff_profile`/`timezone`/`enable_mpc`/`battery_capacity_kwh` options plus `ChronosCastMpcScheduleSensor` to HACS, and ONNX options to the HAOS add-on.
- **Publish & Sub-Hourly Scoring Fixes**: Forwarded `load_cost_forecast` and `prod_price_forecast` on `POST /api/publish/emhass`, optional `tariff_summary` and `mpc_schedule` on `POST /api/publish/hafo`, and true `forecast_runs.step_minutes` (15, 30, or 60) through `CalibrationStore.auto_score_pending_runs` and `_build_ha_actuals_fetcher`.

### What's New in v1.1.0

- **Built-in HiGHS Chance-Constrained MILP MPC Optimizer (`optimizer.py`)**: Schedules home batteries, EV charging deadlines, and binary or continuous heat-pump/deferrable loads over calibrated `p10`/`p50`/`p90` quantiles with strict binary charge/discharge and grid import/export exclusivity under negative tariffs, optional `chronoscast[mpc]` dependency degradation (`HTTP 503` when SciPy is absent), dedicated `POST /api/optimize/mpc`, opt-in `ForecastRequest.mpc_config`, and Home Assistant sensor, MQTT + Discovery, and EMHASS schedule exporters.
- **Opt-in Quantized ONNX/INT8 Edge Adapter (`forecaster.py`, `translator.py`)**: Lightweight `OnnxQuantizedPipelineAdapter` and `OnnxQuantizedTextEncoder` (`CHRONOSCAST_INFERENCE_BACKEND=onnx_int8`) with lazy optional `chronoscast[onnx]` imports, deterministic hashing tokenization, statement-hint steering fallback, and runtime footprint diagnostics.

### What's New in v1.0.0

- **Flagship Web Dashboard**: System-aware Dark and Light theme toggle (`color-scheme: light dark`), native `<dialog>` settings and connection-test modal, "Now vs. Next" hero strip (current tier, plunge pricing alerts, cheapest 3-hour charge window, next peak alert, and net bill savings vs. flat rate), and an interactive dual-axis inline SVG fan chart with nested `p25-p75` (50%) and `p10-p90` (80%) ribbons, PV, net grid flow, tariff overlay, and shaded Chronos-3 statement bands.
- **Tariff Engine (`tariffs.py`)**: Evaluates `tou_peak_offpeak`, `dynamic_spot` (with midday solar dips and plunge pricing detection), `flat`, `custom`, and live Home Assistant tariff sensors (Nord Pool, Octopus Agile, Amber Electric, Tibber) in your configured local IANA timezone with net import cost, PV export credits, daily standing charges, and EMHASS `load_cost_forecast` / `prod_price_forecast` alignment.
- **Multi-Clause Text Steering & Conformal Calibration**: Compound prompts such as `"Hosting 6 guests Sat-Sun + EV charging Saturday night"` emit distinct validated `StatementRecord` windows with human explanations, optional split-conformal `p10/p90` calibration margins, PV dampening (`0.1` to `1.5`), and CUDA VRAM reporting.
- **Scenario Presets, CSV Upload & Export Studio**: Persisted SQLite saved scenarios (`GET/POST/DELETE /api/scenarios`), drag-and-drop CSV history uploads (`POST /api/upload-csv`), RFC-4180 CSV export (`POST /api/export/csv`), ready-to-paste Home Assistant YAML snippets (`GET /api/ha-snippet`), and live connection diagnostics (`POST /api/connections/test`).

</details>

<details><summary><strong>Home Assistant OS Add-on &amp; HACS Companion Integration</strong></summary>

### Home Assistant OS Add-on (Supervisor + Ingress)

1. In Home Assistant, go to **Settings > Add-ons > Add-on Store > Repositories** and add `https://github.com/Booyaka101/chronoscast` (defined by `repository.yaml` and `chronoscast_addon/config.yaml`).
2. Install and start **ChronosCast**. `chronoscast_addon/run.sh` automatically wires `HA_URL=http://supervisor/core`, `HA_TOKEN=$SUPERVISOR_TOKEN`, and `CHRONOSCAST_DATA_DIR=/data`.
3. Open **ChronosCast** directly in the Home Assistant sidebar via native **Ingress** (`ingress_port: 8790`, relative `./api/...` routing).

### HACS Companion Integration

1. Copy `custom_components/chronoscast` into your Home Assistant `config/custom_components/chronoscast` directory (or add this repository as a custom HACS integration repository).
2. Restart Home Assistant.
3. Go to **Settings > Devices & Services > Add Integration** and search for **ChronosCast**.
4. Enter your worker URL (default `http://127.0.0.1:8790`), load entity (`sensor.home_power`), optional solar entity (`sensor.solar_power`), tariff (`0.28`), and poll interval (`30` minutes).

Home Assistant will create `ChronosCast Load Forecast` and `ChronosCast Solar Forecast` sensors (plus an optional `ChronosCast MPC Schedule` sensor when `enable_mpc` is turned on) with HAFO/HAEO-compatible attributes, tariff profile/timezone/step resolution options, and cheapest charge window metadata.

</details>

<details><summary><strong>CLI Usage &amp; Configuration</strong></summary>

### CLI Usage

```bash
# Start API server and dashboard
chronoscast serve --host 127.0.0.1 --port 8790

# Run a 48-hour forecast with what-if text steering, local timezone, tariff profile, and conformal bands
chronoscast forecast --horizon 48 --timezone Australia/Sydney --scenario "Hosting 6 guests Sat-Sun + EV charging Saturday night" --tariff-profile dynamic_spot --pv-dampening 0.9 --conformal

# Run the built-in HiGHS MILP MPC optimizer from a JSON config (optional --inference-backend onnx_int8)
chronoscast forecast --horizon 24 --mpc-config battery.json --output mpc

# Push forecasts (and optional MPC schedule sensor) to Home Assistant and EMHASS
chronoscast publish --ha-url http://homeassistant.local:8123 --ha-token YOUR_TOKEN --emhass-url http://homeassistant.local:5000 --mpc-config battery.json

# Benchmark latency, steering delta, and calibration metrics
chronoscast benchmark --model amazon/chronos-3-tiny --device cpu
```

### Configuration

Configure via environment variables, `chronoscast.json`, or the dashboard Settings modal (persisted to `data/settings.json`):

- `CHRONOSCAST_MODEL_ID`: Hugging Face model ID (default `amazon/chronos-3-base`).
- `CHRONOSCAST_DEVICE`: `auto`, `cuda`, or `cpu` (default `auto`).
- `CHRONOSCAST_PORT` / `CHRONOSCAST_HOST`: Bind address (default `127.0.0.1:8790`).
- `CHRONOSCAST_HA_URL`, `CHRONOSCAST_HA_TOKEN`, `CHRONOSCAST_HA_DB_PATH`: Home Assistant REST API or SQLite recorder path.
- `CHRONOSCAST_HA_TARIFF_ENTITY`: Optional Home Assistant live tariff entity (supports Nord Pool, Octopus Agile, Amber Electric, Tibber, and generic HAFO/scalar rate sensors).
- `CHRONOSCAST_HA_PV_FORECAST_ENTITY`: Optional external Home Assistant PV forecast entity (supports Solcast `detailedForecast`/`detailedHourly`, RoofCast/HAFO `forecast`, and Forecast.Solar `watts` pass-through).
- `CHRONOSCAST_CALENDAR_ENTITIES`: Comma-separated or JSON list of HA calendar entities.
- `CHRONOSCAST_EMHASS_URL`: EMHASS base URL for MPC optimization pushes.
- `CHRONOSCAST_OLLAMA_URL`, `CHRONOSCAST_OLLAMA_MODEL`: Optional local Ollama server for LLM-assisted text translation.
- `CHRONOSCAST_OPEN_METEO_LAT`, `CHRONOSCAST_OPEN_METEO_LON`: Site coordinates for weather covariates.
- `CHRONOSCAST_TARIFF_PROFILE`, `CHRONOSCAST_TARIFF_PER_KWH`, `CHRONOSCAST_EXPORT_TARIFF_PER_KWH`, `CHRONOSCAST_STANDING_CHARGE_PER_DAY`, `CHRONOSCAST_CURRENCY`: Tariff schedule and cost model settings.
- `CHRONOSCAST_TIMEZONE`: IANA timezone for local TOU/spot rate evaluation and chart/window display (default `UTC`; e.g., `Australia/Sydney`, `Europe/London`, `America/New_York`, or `local`; also configurable in the dashboard Settings modal).
- `CHRONOSCAST_INFERENCE_BACKEND`, `CHRONOSCAST_ONNX_MODEL_PATH`, `CHRONOSCAST_ONNX_QUANTIZATION`: Opt-in quantized ONNX/INT8 edge inference adapter (`torch` default, or `onnx_int8` with `pip install "chronoscast[onnx]"`).
- `CHRONOSCAST_PV_DAMPENING`, `CHRONOSCAST_CONFORMAL_CALIBRATE`: Default solar PV scaling (`0.1` to `1.5`) and conformal interval calibration toggle.
- `CHRONOSCAST_DATA_DIR`: Directory for weather cache, translation cache, `settings.json`, uploaded CSVs, and `calibration.db` (default `data`).
- `CHRONOSCAST_AUTO_PUBLISH`: Set to `1` to enable background periodic publishing and automatic scoring of elapsed forecast runs.

</details>

<details><summary><strong>Tariffs, Timezones &amp; Live Calibration</strong></summary>

- **Local Timezone TOU/Spot**: TOU peak/off-peak windows and `dynamic_spot` diurnal curves evaluate hours in your configured IANA timezone (`Settings.timezone`, `ForecastRequest.timezone`, or `--timezone`) via `zoneinfo.ZoneInfo` (or system local timezone when set to `local`), while keeping all output timestamps in explicit `+00:00` UTC ISO8601.
- **Live HA Tariff Sensors & Solar Surplus Window**: When `ha_url`, `ha_token`, and `ha_tariff_entity` are set, ChronosCast queries `/api/states/{ha_tariff_entity}` and extracts interval rates for **Nord Pool** (`raw_today`/`raw_tomorrow` or `today`/`tomorrow`), **Octopus Agile** (`rates`), **Amber Electric** (`forecasts`), **Tibber** (`prices`), and generic HAFO/scalar sensors, falling back cleanly to the selected tariff profile if unreachable. `evaluate_tariff` also computes `solar_surplus_window` (`find_solar_surplus_window`), identifying the highest-yield contiguous window where `pv - load >= 0.1 kW` for EV/hot-water self-consumption.
- **External PV Pass-Through (`ha_pv_forecast_entity`)**: When configured, ChronosCast consumes **Solcast** (`detailedForecast`/`detailedHourly`), **RoofCast/HAFO** (`forecast`), or **Forecast.Solar** (`watts`) directly (`pv_source="ha_sensor:<entity>"`) and skips Chronos-3 PV inference.
- **Messy Meter Hygiene (`DataQualityReport`)**: `sanitize_meter_series` and `parse_uploaded_csv_bytes_with_report` drop and count `unavailable`/`unknown`/non-numeric states, detect cumulative `kWh` counters with inverter resets to `0`, auto-scale `W -> kW` series, clamp telemetry spikes (`> max_kw_clamp` or `> Q3 + 8 * IQR`), and fill gaps on a uniform tz-naive UTC grid.
- **Realized Scoring & Real Chronos-3 Backtest**: `POST /api/calibration/score` scores elapsed stored runs against realized HA actuals (`load_ha_rest` / `load_ha_sqlite`), while `POST /api/calibration/backtest` (**Run Chronos-3 Backtest** in the Accuracy tab) runs real out-of-sample `ChronosForecaster` inference across held-out historical windows and compares skill against 7-day `historical_shift`.

</details>

<details><summary><strong>API Endpoints &amp; HAFO / EMHASS Payloads</strong></summary>

### API Endpoints

- `GET /api/health`: Runtime health, version (`1.3.0`), model, device, `hardware_mode`, `timezone`, `ha_tariff_entity`, `inference_backend`, `mpc_available`, `onnx_available`, CUDA/VRAM status, available models, and tariff profile.
- `GET /api/demo` / `POST /api/forecast`: Full quantile forecast (`p10`, `p25`, `p50`, `p75`, `p90`), PV forecast (`pv_source`), `data_quality` report, active Chronos-3 statements, tariff schedule/summary (`source`, `timezone`, `solar_surplus_window`), HAFO payload, EMHASS MPC payload, and optional built-in chance-constrained MILP schedule when `mpc_config` is provided.
- `POST /api/optimize/mpc`: Built-in HiGHS/SciPy chance-constrained MILP battery, EV deadline, and heat-pump/deferrable load MPC optimizer over calibrated `p10`/`p50`/`p90` quantiles (install optional solver extra via `pip install "chronoscast[mpc]"`). Returns the optimized schedule plus Home Assistant sensor, MQTT + Discovery, and EMHASS-compatible schedule exports.
- `GET /api/calibration`: Calibration summary vs. `historical_shift`, scored runs, and 24-hour hourly MAE profile.
- `POST /api/calibration/score`: Score elapsed stored forecast runs against realized Home Assistant actuals and return `ScoreRunsResponse`.
- `POST /api/calibration/backtest`: Run real out-of-sample Chronos-3 backtest windows against held-out history and return `BacktestResponse`.
- `GET/POST/DELETE /api/scenarios`: Persisted scenario presets CRUD.
- `GET/PUT /api/settings`: Inspect and persist runtime settings (rejects port `8787`).
- `POST /api/connections/test`: Probe Home Assistant, EMHASS, Open-Meteo, and Ollama connectivity with latency measurements.
- `POST /api/upload-csv`: Upload CSV history (multipart file or JSON) and return normalized summary, `data_quality`, and `upload_id`.
- `POST /api/export/csv`: Export forecast curves, net grid flow, and tariff rates as RFC-4180 CSV.
- `GET /api/ha-snippet`: Generate ready-to-paste Home Assistant YAML (`rest_command` and template sensor).
- `POST /api/publish/hafo`, `POST /api/publish/mpc` & `POST /api/publish/emhass`: Push HAFO forecasts (with optional `tariff_summary`/`mpc_schedule`), dedicated MPC schedule sensors, and EMHASS payloads (with `load_cost_forecast`/`prod_price_forecast`) live to Home Assistant and EMHASS.

### Home Assistant (HAFO / HAEO) and EMHASS Integration

- **HAFO / HAEO Sensor Schema**: `POST /api/publish/hafo` and the HACS integration expose `source_entity`, `last_forecast_update`, `forecast` (`[{time, value}]`), `p10`, `p25`, `p75`, `p90`, `tariff_summary`, and `attribution`.
- **EMHASS MPC**: `POST /api/publish/emhass` posts `load_power_forecast`, `pv_power_forecast` (aligned in Watts), `prediction_horizon`, `load_cost_forecast`, `prod_price_forecast`, and optional `soc_init` / `soc_final` to `POST {emhass_url}/action/naive-mpc-optim`.

</details>

<details><summary><strong>Running Tests</strong></summary>

```powershell
.\.venv\Scripts\pytest.exe -v
```

</details>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset=".github/assets/divider-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset=".github/assets/divider-light.svg" />
  <img alt="" src=".github/assets/divider-light.svg" width="100%" />
</picture>

## Attribution

Weather data by [Open-Meteo.com](https://open-meteo.com/) ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)).

If ChronosCast helps with your Home Assistant forecasting setup, you can support maintenance via [GitHub Sponsors](https://github.com/sponsors/Booyaka101).

Licensed under the [Apache License 2.0](LICENSE) by Christo Bosch.
