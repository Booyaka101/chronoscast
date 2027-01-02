# Changelog

## 1.3.0

- Upgraded the web dashboard to Booyaka Design System v3 (Shell C sidebar navigation, Pure Paper Light / Crisp Obsidian Dark themes, Signal Terracotta accent, and `booyaka:theme` persistence).
- Added live sidebar run metadata and section badges, Accuracy coverage ring gauge, keyboard shortcuts popover (`?`), and `Ctrl+Enter` / `/` / `?` / `Esc` shortcuts.
- Fixed `?embed=1` layout width by collapsing the `.app-shell` grid to a single column and scoped the `1100px` KPI strip borders for `.cal-metrics` and `.mpc-metrics`.

## 1.2.0

- Added `inference_backend`, `onnx_model_path`, and `onnx_quantization` options to `config.yaml` and `run.sh`.
- Wired the built-in HiGHS MILP MPC optimizer into the web dashboard's new `Optimizer` tab with battery SoC/dispatch SVG chart and `POST /api/publish/mpc`.
- Fixed dropped EMHASS tariff vectors, dropped HAFO `tariff_summary`/`mpc_schedule` fields, and sub-hourly calibration scoring (`15m`/`30m`/`60m`).

## 1.1.0

- Added built-in HiGHS/SciPy chance-constrained MILP battery, EV deadline, and heat-pump/deferrable load MPC optimization (`POST /api/optimize/mpc`) with HA sensor, MQTT + Discovery, and EMHASS schedule exports.
- Added opt-in quantized ONNX/INT8 inference adapter hook (`CHRONOSCAST_INFERENCE_BACKEND=onnx_int8`) for lightweight edge deployments.

## 1.0.0

- Initial Home Assistant OS Add-on release with Supervisor Ingress (`port 8790`) and automatic `SUPERVISOR_TOKEN` wiring.
- Added CPU-friendly `amazon/chronos-3-tiny` defaults for `amd64` and `aarch64`.
- Added support for local timezone TOU/spot tariffs, external PV forecast pass-through, messy meter hygiene, and realized Chronos-3 backtesting.
