# ChronosCast v1.0.0

ChronosCast is a local, text-steered household electrical load, solar PV, and tariff forecaster for Home Assistant, HAFO/HAEO, and EMHASS, built on Amazon Chronos-3.

## Why ChronosCast

Existing Home Assistant energy forecasting tools leave gaps when household schedules change, tariffs vary dynamically, or sensor histories have missing intervals:

- **HAFO (`historical_shift`)**: Shifts prior weeks forward by calendar offset. It ignores weather forecasts and cannot react to planned one-off events like weekend guests or overnight EV charging.
- **EMHASS `mlforecaster`**: Trains per-entity tabular models that are sensitive to gaps and short histories, often failing during `lags_opt` hyperparameter search when sensors drop to `unavailable` or `unknown`.
- **RoofCast**: Targets rooftop solar PV production only, without household demand curves, probabilistic cost bands, or scenario conditioning.
- **`psweens/ml-forecast-lab`**: Uses earlier Chronos-Bolt checkpoints without Chronos-3 text steering, local what-if scenario parsing, or native HAFO/HAEO and EMHASS publishers.

ChronosCast pairs zero-shot probabilistic Chronos-3 forecasting with Open-Meteo weather covariates, tariff-aware net bill optimization, and plain-English scenario steering on your own machine.

## What's New in v1.0.0

- **Flagship Web Dashboard**: System-aware Dark and Light theme toggle (`color-scheme: light dark`), native `<dialog>` settings and connection-test modal, "Now vs. Next" hero strip (current tier, plunge pricing alerts, cheapest 3-hour charge window, next peak alert, and net bill savings vs. flat rate), and an interactive dual-axis inline SVG fan chart with nested `p25-p75` (50%) and `p10-p90` (80%) ribbons, PV, net grid flow, tariff overlay, and shaded Chronos-3 statement bands.
- **Tariff Engine (`tariffs.py`)**: Evaluates `tou_peak_offpeak`, `dynamic_spot` (with midday solar dips and plunge pricing detection), `flat`, and `custom` schedules with net import cost, PV export credits, daily standing charges, and EMHASS `load_cost_forecast` / `prod_price_forecast` alignment.
- **Multi-Clause Text Steering & Conformal Calibration**: Compound prompts such as `"Hosting 6 guests Sat-Sun + EV charging Saturday night"` emit distinct validated `StatementRecord` windows with human explanations, optional split-conformal `p10/p90` calibration margins, PV dampening (`0.1` to `1.5`), and CUDA VRAM reporting.
- **Scenario Presets, CSV Upload & Export Studio**: Persisted SQLite saved scenarios (`GET/POST/DELETE /api/scenarios`), drag-and-drop CSV history uploads (`POST /api/upload-csv`), RFC-4180 CSV export (`POST /api/export/csv`), ready-to-paste Home Assistant YAML snippets (`GET /api/ha-snippet`), and live connection diagnostics (`POST /api/connections/test`).

## Architecture and Models

- **CUDA + CPU Fallback**: Configured for `amazon/chronos-3-base` (`bfloat16`) on NVIDIA GPUs such as an RTX 4090 (~2.0 GB peak VRAM including the `Qwen/Qwen3-Embedding-0.6B` text encoder). Supports `amazon/chronos-3-small`, `amazon/chronos-3-mini`, and `amazon/chronos-3-tiny`, automatically falling back to `amazon/chronos-3-tiny` on CPU (`float32`) if CUDA is unavailable or OOM occurs.
- **Zero-Bedrock `LocalTextTranslator`**: Implements `chronos.chronos3.text.Translator` locally with zero AWS Bedrock dependency. A deterministic rule parser splits multi-clause household events (guests, EV charging, vacations, heat-pump schedules, and Home Assistant calendar events) into validated `ForecastTexts` windows, optionally backed by a local Ollama endpoint, with disk JSON caching.
- **Gap and DST Safe Ingestion**: Reads Home Assistant `home-assistant_v2.db` SQLite (`states_meta` + `states`), Home Assistant REST history, or uploaded CSV/Parquet files (including standard `timestamp,value` and Home Assistant `entity_id,state,last_changed` exports). Short gaps up to 2 hours are forward-filled and longer gaps are smoothly interpolated before converting all timestamps to timezone-naive UTC for `chronos` compatibility. Output timestamps use explicit `+00:00` UTC offsets.

## Quickstart

### Windows (Local `.venv`)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
.\start-windows.ps1
```

The server and web dashboard listen on `http://127.0.0.1:8790` (port `8787` is reserved and rejected by design).

### Docker Compose (NVIDIA GPU)

```bash
docker compose up --build
```

`docker-compose.yml` reserves 1 NVIDIA GPU, exposes `8790:8790`, and persists caches, uploaded CSVs, settings, and calibration history in `./data:/app/data`.

### CLI Usage

```bash
# Start API server and dashboard
chronoscast serve --host 127.0.0.1 --port 8790

# Run a 48-hour forecast with what-if text steering, tariff profile, and conformal bands
chronoscast forecast --horizon 48 --scenario "Hosting 6 guests Sat-Sun + EV charging Saturday night" --tariff-profile dynamic_spot --pv-dampening 0.9 --conformal

# Push forecasts to Home Assistant and EMHASS
chronoscast publish --ha-url http://homeassistant.local:8123 --ha-token YOUR_TOKEN --emhass-url http://homeassistant.local:5000

# Benchmark latency, steering delta, and calibration metrics
chronoscast benchmark --model amazon/chronos-3-tiny --device cpu
```

### Configuration

Configure via environment variables, `chronoscast.json`, or the dashboard Settings modal (persisted to `data/settings.json`):

- `CHRONOSCAST_MODEL_ID`: Hugging Face model ID (default `amazon/chronos-3-base`).
- `CHRONOSCAST_DEVICE`: `auto`, `cuda`, or `cpu` (default `auto`).
- `CHRONOSCAST_PORT` / `CHRONOSCAST_HOST`: Bind address (default `127.0.0.1:8790`).
- `CHRONOSCAST_HA_URL`, `CHRONOSCAST_HA_TOKEN`, `CHRONOSCAST_HA_DB_PATH`: Home Assistant REST API or SQLite recorder path.
- `CHRONOSCAST_HA_TARIFF_ENTITY`: Optional Home Assistant live tariff entity.
- `CHRONOSCAST_CALENDAR_ENTITIES`: Comma-separated or JSON list of HA calendar entities.
- `CHRONOSCAST_EMHASS_URL`: EMHASS base URL for MPC optimization pushes.
- `CHRONOSCAST_OLLAMA_URL`, `CHRONOSCAST_OLLAMA_MODEL`: Optional local Ollama server for LLM-assisted text translation.
- `CHRONOSCAST_OPEN_METEO_LAT`, `CHRONOSCAST_OPEN_METEO_LON`: Site coordinates for weather covariates.
- `CHRONOSCAST_TARIFF_PROFILE`, `CHRONOSCAST_TARIFF_PER_KWH`, `CHRONOSCAST_EXPORT_TARIFF_PER_KWH`, `CHRONOSCAST_STANDING_CHARGE_PER_DAY`, `CHRONOSCAST_CURRENCY`: Tariff schedule and cost model settings.
- `CHRONOSCAST_PV_DAMPENING`, `CHRONOSCAST_CONFORMAL_CALIBRATE`: Default solar PV scaling (`0.1` to `1.5`) and conformal interval calibration toggle.
- `CHRONOSCAST_DATA_DIR`: Directory for weather cache, translation cache, `settings.json`, uploaded CSVs, and `calibration.db` (default `data`).
- `CHRONOSCAST_AUTO_PUBLISH`: Set to `1` to enable background periodic publishing.

## API Endpoints

- `GET /api/health`: Runtime health, version (`1.0.0`), model, device, CUDA/VRAM status, available models, and tariff profile.
- `GET /api/demo` / `POST /api/forecast`: Full quantile forecast (`p10`, `p25`, `p50`, `p75`, `p90`), PV forecast, active Chronos-3 statements, tariff schedule/summary, HAFO payload, and EMHASS MPC payload.
- `GET /api/calibration`: Calibration summary vs. `historical_shift`, recent runs, and 24-hour hourly MAE profile.
- `GET/POST/DELETE /api/scenarios`: Persisted scenario presets CRUD.
- `GET/PUT /api/settings`: Inspect and persist runtime settings (rejects port `8787`).
- `POST /api/connections/test`: Probe Home Assistant, EMHASS, Open-Meteo, and Ollama connectivity with latency measurements.
- `POST /api/upload-csv`: Upload CSV history (multipart file or JSON) and return normalized summary + `upload_id`.
- `POST /api/export/csv`: Export forecast curves, net grid flow, and tariff rates as RFC-4180 CSV.
- `GET /api/ha-snippet`: Generate ready-to-paste Home Assistant YAML (`rest_command` and template sensor).
- `POST /api/publish/hafo` & `POST /api/publish/emhass`: Push forecasts live to Home Assistant and EMHASS.

## Home Assistant (HAFO / HAEO) and EMHASS Integration

- **HAFO / HAEO Sensor Schema**: `POST /api/publish/hafo` and the HACS integration expose `source_entity`, `last_forecast_update`, `forecast` (`[{time, value}]`), `p10`, `p25`, `p75`, `p90`, `tariff_summary`, and `attribution`.
- **EMHASS MPC**: `POST /api/publish/emhass` posts `load_power_forecast`, `pv_power_forecast` (aligned in Watts), `prediction_horizon`, `load_cost_forecast`, `prod_price_forecast`, and optional `soc_init` / `soc_final` to `POST {emhass_url}/action/naive-mpc-optim`.

## HACS Companion Integration

1. Copy `custom_components/chronoscast` into your Home Assistant `config/custom_components/chronoscast` directory (or add this repository as a custom HACS integration repository).
2. Restart Home Assistant.
3. Go to **Settings > Devices & Services > Add Integration** and search for **ChronosCast**.
4. Enter your worker URL (default `http://127.0.0.1:8790`), load entity (`sensor.home_power`), optional solar entity (`sensor.solar_power`), tariff (`0.28`), and poll interval (`30` minutes).

Home Assistant will create `ChronosCast Load Forecast` and `ChronosCast Solar Forecast` sensors with HAFO/HAEO-compatible attributes and cheapest charge window metadata.

## Running Tests

```powershell
.\.venv\Scripts\pytest.exe -v
```

## Attribution

Weather data by [Open-Meteo.com](https://open-meteo.com/) ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)).
