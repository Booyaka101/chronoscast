#!/usr/bin/env bash
set -euo pipefail

export CHRONOSCAST_DATA_DIR="${CHRONOSCAST_DATA_DIR:-/data}"
export HF_HOME="${HF_HOME:-/data/hf}"
export CHRONOSCAST_DEVICE="${CHRONOSCAST_DEVICE:-cpu}"

if [ -n "${SUPERVISOR_TOKEN:-}" ]; then
    export CHRONOSCAST_HA_URL="${CHRONOSCAST_HA_URL:-http://supervisor/core}"
    export HA_URL="${HA_URL:-http://supervisor/core}"
    export CHRONOSCAST_HA_TOKEN="${CHRONOSCAST_HA_TOKEN:-${SUPERVISOR_TOKEN}}"
    export HA_TOKEN="${HA_TOKEN:-${SUPERVISOR_TOKEN}}"
fi

if [ -f /data/options.json ]; then
    eval "$(python3 - <<'PY'
import json, shlex
from pathlib import Path

opts = json.loads(Path('/data/options.json').read_text(encoding='utf-8'))
mapping = {
    'model_id': 'CHRONOSCAST_MODEL_ID',
    'tariff_profile': 'CHRONOSCAST_TARIFF_PROFILE',
    'tariff_per_kwh': 'CHRONOSCAST_TARIFF_PER_KWH',
    'export_tariff_per_kwh': 'CHRONOSCAST_EXPORT_TARIFF_PER_KWH',
    'standing_charge_per_day': 'CHRONOSCAST_STANDING_CHARGE_PER_DAY',
    'currency': 'CHRONOSCAST_CURRENCY',
    'timezone': 'CHRONOSCAST_TIMEZONE',
    'open_meteo_lat': 'CHRONOSCAST_OPEN_METEO_LAT',
    'open_meteo_lon': 'CHRONOSCAST_OPEN_METEO_LON',
    'ha_tariff_entity': 'CHRONOSCAST_HA_TARIFF_ENTITY',
    'ha_pv_forecast_entity': 'CHRONOSCAST_HA_PV_FORECAST_ENTITY',
    'emhass_url': 'CHRONOSCAST_EMHASS_URL',
    'ollama_url': 'CHRONOSCAST_OLLAMA_URL',
    'ollama_model': 'CHRONOSCAST_OLLAMA_MODEL',
    'pv_dampening': 'CHRONOSCAST_PV_DAMPENING',
    'conformal_calibrate': 'CHRONOSCAST_CONFORMAL_CALIBRATE',
    'inference_backend': 'CHRONOSCAST_INFERENCE_BACKEND',
    'onnx_model_path': 'CHRONOSCAST_ONNX_MODEL_PATH',
    'onnx_quantization': 'CHRONOSCAST_ONNX_QUANTIZATION',
}
for key, env_key in mapping.items():
    val = opts.get(key)
    if val is None or val == '':
        continue
    if isinstance(val, bool):
        val = 'true' if val else 'false'
    print(f'export {env_key}={shlex.quote(str(val))}')

if opts.get('auto_publish'):
    print('export CHRONOSCAST_AUTO_PUBLISH=1')
PY
)"
fi

mkdir -p "${CHRONOSCAST_DATA_DIR}" "${HF_HOME}"
exec chronoscast serve --host 0.0.0.0 --port 8790
