# ChronosCast Home Assistant Add-on

ChronosCast provides local probabilistic household electrical load, solar PV, and tariff forecasts powered by Amazon Chronos-3 directly inside Home Assistant via Ingress.

## Features

- **Zero-Config Home Assistant Integration**: Automatically wires `HA_URL=http://supervisor/core` and `HA_TOKEN=$SUPERVISOR_TOKEN` when launched by the Home Assistant Supervisor.
- **Native Ingress Panel**: Opens directly in your Home Assistant sidebar without exposing external ports.
- **CPU-Friendly Default**: Uses `amazon/chronos-3-tiny` on CPU (`amd64` and `aarch64`), with optional larger checkpoints on systems with 4 GB+ RAM.
- **External PV & Live Tariff Support**: Optionally consume Solcast, RoofCast, or Forecast.Solar PV forecast entities alongside Nord Pool, Octopus Agile, Amber Electric, or Tibber tariff sensors.
- **Automated Meter Hygiene**: Handles `unavailable`/`unknown` gaps, cumulative `kWh` counter resets, Watt-to-kW scaling, and telemetry outlier spikes cleanly.

## Configuration

| Option | Default | Description |
| --- | --- | --- |
| `model_id` | `amazon/chronos-3-tiny` | Chronos-3 checkpoint (`tiny`, `mini`, `small`, or `base`) |
| `tariff_profile` | `tou_peak_offpeak` | Tariff model (`flat`, `tou_peak_offpeak`, `dynamic_spot`, or `custom`) |
| `tariff_per_kwh` | `0.28` | Base import rate per kWh |
| `export_tariff_per_kwh` | `0.08` | Solar export feed-in rate per kWh |
| `standing_charge_per_day` | `0.45` | Fixed daily grid standing charge |
| `currency` | `USD` | Display currency symbol/code |
| `timezone` | `UTC` | IANA timezone for local TOU/spot evaluation (e.g. `Australia/Sydney`) |
| `open_meteo_lat` / `open_meteo_lon` | `52.52` / `13.41` | Site latitude and longitude for Open-Meteo weather covariates |
| `ha_tariff_entity` | `""` | Optional live HA tariff sensor entity ID |
| `ha_pv_forecast_entity` | `""` | Optional external Solcast/RoofCast/Forecast.Solar PV entity ID |
| `emhass_url` | `""` | Optional EMHASS base URL for MPC optimization pushes |
| `ollama_url` / `ollama_model` | `""` / `llama3.2` | Optional local Ollama endpoint for LLM text translation |
| `pv_dampening` | `1.0` | Solar PV scaling factor (`0.1` to `1.5`) |
| `conformal_calibrate` | `false` | Expand `p10`/`p90` intervals using empirical calibration margins |
| `auto_publish` | `false` | Enable periodic HAFO/EMHASS publishing and realized run scoring |
| `inference_backend` | `torch` | Inference backend (`torch` or `onnx_int8`) |
| `onnx_model_path` | `""` | Optional path to a quantized ONNX model when using `onnx_int8` |
| `onnx_quantization` | `int8` | Quantization format (`int8`, `uint8`, `fp16`, or `fp32`) |
