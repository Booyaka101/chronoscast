"""CPU-only unit tests for the opt-in quantized ONNX/INT8 forecaster and text encoder adapters."""

from __future__ import annotations

import importlib
import types
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

import chronoscast.server as server_mod
import chronoscast.translator as translator_mod
from chronoscast.config import Settings
from chronoscast.forecaster import (
    ChronosForecaster,
    OnnxQuantizedPipelineAdapter,
    OnnxRuntimeUnavailableError,
    is_onnx_runtime_available,
)
from chronoscast.models import WeatherSummary
from chronoscast.translator import (
    LocalTextTranslator,
    OnnxQuantizedTextEncoder,
    create_onnx_session,
)


@dataclass
class _InputMeta:
    name: str


class _MockOnnxTextSession:
    """Deterministic mock ONNX/INT8 text encoder session (zero downloads)."""

    def __init__(self, *, output_3d: bool = True, dim: int = 16) -> None:
        self.output_3d = output_3d
        self.dim = dim
        self.calls: list[dict[str, np.ndarray]] = []

    def get_inputs(self) -> list[_InputMeta]:
        return [_InputMeta("input_ids"), _InputMeta("attention_mask")]

    def run(self, _output_names: Any, feed: dict[str, np.ndarray]) -> list[np.ndarray]:
        self.calls.append(feed)
        ids = np.asarray(feed["input_ids"], dtype=np.float32)
        batch, seq_len = ids.shape
        basis = np.arange(1, self.dim + 1, dtype=np.float32)
        if self.output_3d:
            out = np.sin(ids[:, :, None] * 0.01 * basis[None, None, :]) + 0.25
            return [out.astype(np.float32)]
        pooled = np.mean(ids, axis=1, keepdims=True)
        out2d = np.cos(pooled * 0.01 * basis[None, :]) + 0.5
        return [out2d.astype(np.float32)]


class _MockOnnxForecastSession:
    """Deterministic mock ONNX/INT8 forecast session supporting optional text_embeddings."""

    def __init__(
        self,
        *,
        horizon: int = 48,
        accept_text_embeddings: bool = False,
        transpose_output: bool = False,
    ) -> None:
        self.horizon = horizon
        self.accept_text_embeddings = accept_text_embeddings
        self.transpose_output = transpose_output
        self.calls: list[dict[str, Any]] = []

    def get_inputs(self) -> list[_InputMeta]:
        inputs = [_InputMeta("context"), _InputMeta("future_covariates")]
        if self.accept_text_embeddings:
            inputs.append(_InputMeta("text_embeddings"))
        return inputs

    def run(self, _output_names: Any, feed: dict[str, Any]) -> list[np.ndarray]:
        self.calls.append(feed)
        ctx = np.asarray(feed["context"], dtype=np.float32)
        mean_val = float(np.mean(ctx[:, -24:])) if ctx.shape[1] >= 24 else float(np.mean(ctx))
        boost = 0.0
        if "text_embeddings" in feed:
            emb = np.asarray(feed["text_embeddings"], dtype=np.float32)
            boost = 0.8 + 0.2 * float(np.mean(np.abs(emb)))

        steps = np.arange(self.horizon, dtype=np.float32)
        wave = 0.25 * np.sin(2.0 * np.pi * steps / 24.0)
        p50 = np.maximum(0.2, mean_val + wave + boost)
        q_stack = np.stack(
            [
                np.maximum(0.05, p50 - 0.35),
                np.maximum(0.10, p50 - 0.15),
                p50,
                p50 + 0.20,
                p50 + 0.45,
            ],
            axis=0,
        )  # (5, H)
        if self.transpose_output:
            return [q_stack.T[None, :, :].astype(np.float32)]
        return [q_stack[None, :, :].astype(np.float32)]


def test_onnx_quantized_text_encoder_and_translator_integration(
    synthetic_history_df: pd.DataFrame,
) -> None:
    session_3d = _MockOnnxTextSession(output_3d=True, dim=16)
    translator = LocalTextTranslator.from_onnx(session=session_3d, quantization="int8")

    texts, records = translator.translate_household(
        df=synthetic_history_df,
        future_df=None,
        scenario_text="Hosting 6 guests Sat-Sun + 7kW EV charging tonight",
        calendar_events=[],
        prediction_length=48,
    )
    assert texts is not None
    assert len(records) == 2

    embs = translator.encode_statements(records)
    assert embs is not None
    assert embs.shape == (2, 16)
    assert embs.dtype == np.float32
    norms = np.linalg.norm(embs, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-5)
    assert len(session_3d.calls) == 1

    # Also test 2D output session and footprint metadata
    session_2d = _MockOnnxTextSession(output_3d=False, dim=8)
    enc_2d = OnnxQuantizedTextEncoder(session=session_2d, quantization="uint8")
    embs_2d = enc_2d.encode(["EV charging overnight"])
    assert embs_2d.shape == (1, 8)
    info = enc_2d.footprint_info()
    assert info["backend"] == "onnx-uint8"
    assert info["providers"] == ["CPUExecutionProvider"]


@pytest.mark.parametrize("accept_text_embeddings", [True, False])
def test_onnx_quantized_forecaster_pipeline_cpu_only(
    synthetic_history_df: pd.DataFrame,
    offline_weather_df: pd.DataFrame,
    tmp_path: Path,
    accept_text_embeddings: bool,
) -> None:
    mock_session = _MockOnnxForecastSession(
        horizon=48,
        accept_text_embeddings=accept_text_embeddings,
        transpose_output=not accept_text_embeddings,
    )
    text_encoder = (
        OnnxQuantizedTextEncoder(session=_MockOnnxTextSession(dim=12), quantization="int8")
        if accept_text_embeddings
        else None
    )
    adapter = OnnxQuantizedPipelineAdapter(
        session=mock_session,
        text_encoder=text_encoder,
        quantization="int8",
        context_length=128,
        prediction_length=64,
    )
    settings = Settings(
        inference_backend="onnx_int8",
        device="cpu",
        data_dir=tmp_path,
    )
    forecaster = ChronosForecaster(settings=settings, onnx_pipeline=adapter)

    hist = synthetic_history_df[["timestamp", "target"]].rename(columns={"target": "value"})
    pv_hist = pd.DataFrame(
        {
            "timestamp": hist["timestamp"],
            "value": (offline_weather_df["shortwave_radiation"].iloc[: len(hist)].to_numpy() / 200.0),
        }
    )

    result = forecaster.forecast(
        history_df=hist,
        weather_df=offline_weather_df,
        prediction_length=48,
        step_minutes=60,
        scenario_text="Hosting 6 guests for 24 hours",
        tariff_per_kwh=0.30,
        pv_history_df=pv_hist,
        pv_dampening=0.8,
        conformal_margin=0.2,
    )

    assert result["inference_backend"] == "onnx_int8"
    assert result["device"] == "onnx-cpu"
    assert result["model_id"].startswith("onnx-int8:")
    assert result["conformal_applied"] is True
    assert result["pv_dampening"] == pytest.approx(0.8)
    assert len(result["baseline"]) == 48
    assert len(result["steered"]) == 48
    assert len(result["pv_forecast"]) == 48
    assert len(result["statements"]) == 1
    assert [a.horizon_hours for a in result["aggregates"]] == [24, 48, 168, 672]

    for pt in (*result["baseline"], *result["steered"], *result["pv_forecast"]):
        assert 0.0 <= pt.p10 <= pt.p25 <= pt.p50 <= pt.p75 <= pt.p90

    steered_delta = max(
        abs(s.p50 - b.p50) for s, b in zip(result["steered"], result["baseline"], strict=True)
    )
    assert steered_delta > 0.1

    if accept_text_embeddings:
        assert any("text_embeddings" in call for call in mock_session.calls)

    fp = adapter.footprint_info()
    assert fp["backend"] == "onnx-int8"
    assert fp["has_text_encoder"] is accept_text_embeddings


def test_create_onnx_session_uses_mocked_onnxruntime_and_reports_size(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    model_file = tmp_path / "chronos_tiny_int8.onnx"
    model_file.write_bytes(b"0" * 2048)

    created_args: dict[str, Any] = {}

    class _FakeSessionOptions:
        def __init__(self) -> None:
            self.graph_optimization_level = None
            self.intra_op_num_threads = 0

    class _FakeGraphOpt:
        ORT_ENABLE_ALL = "ORT_ENABLE_ALL"

    class _FakeInferenceSession:
        def __init__(self, path: str, sess_options: Any = None, providers: Any = None) -> None:
            created_args["path"] = path
            created_args["opt_level"] = sess_options.graph_optimization_level
            created_args["threads"] = sess_options.intra_op_num_threads
            created_args["providers"] = providers

        def get_inputs(self) -> list[_InputMeta]:
            return [_InputMeta("context")]

        def run(self, _outputs: Any, _feed: dict[str, Any]) -> list[np.ndarray]:
            return [np.ones((1, 5, 4), dtype=np.float32)]

    fake_ort = types.SimpleNamespace(
        SessionOptions=_FakeSessionOptions,
        GraphOptimizationLevel=_FakeGraphOpt,
        InferenceSession=_FakeInferenceSession,
    )
    real_import = importlib.import_module

    def fake_import(name: str, package: str | None = None) -> Any:
        if name == "onnxruntime":
            return fake_ort
        return real_import(name, package)

    monkeypatch.setattr(translator_mod.importlib, "import_module", fake_import)
    assert is_onnx_runtime_available() is True

    adapter = OnnxQuantizedPipelineAdapter(
        model_path=model_file,
        quantization="int8",
        intra_op_num_threads=4,
    )
    assert created_args["path"] == str(model_file)
    assert created_args["opt_level"] == "ORT_ENABLE_ALL"
    assert created_args["threads"] == 4
    assert created_args["providers"] == ["CPUExecutionProvider"]
    assert adapter.footprint_info()["model_size_mb"] == pytest.approx(2048 / (1024 * 1024), abs=1e-3)


def test_onnx_graceful_degradation_without_onnxruntime_and_server_503(
    monkeypatch: pytest.MonkeyPatch,
    offline_weather_df: pd.DataFrame,
    tmp_path: Path,
) -> None:
    real_import = importlib.import_module

    def missing_ort(name: str, package: str | None = None) -> Any:
        if name == "onnxruntime":
            raise ModuleNotFoundError("No module named 'onnxruntime'")
        return real_import(name, package)

    monkeypatch.setattr(translator_mod.importlib, "import_module", missing_ort)
    assert is_onnx_runtime_available() is False

    dummy_model = tmp_path / "dummy_int8.onnx"
    dummy_model.write_bytes(b"fake")
    with pytest.raises(OnnxRuntimeUnavailableError, match=r"chronoscast\[onnx\]"):
        create_onnx_session(dummy_model)

    def fake_fetch_weather(*_args: Any, **_kwargs: Any) -> tuple[pd.DataFrame, WeatherSummary]:
        return offline_weather_df.copy(), WeatherSummary(
            source="offline-fixture", points=len(offline_weather_df), cached=True
        )

    monkeypatch.setattr(server_mod, "fetch_weather_covariates", fake_fetch_weather)
    settings = Settings(
        model_id="amazon/chronos-3-tiny",
        device="cpu",
        data_dir=tmp_path,
        onnx_model_path=str(dummy_model),
    )
    monkeypatch.setattr(
        server_mod,
        "get_forecaster",
        lambda cfg: ChronosForecaster(settings=cfg),
    )
    client = TestClient(server_mod.create_app(settings=settings))

    resp = client.post(
        "/api/forecast",
        json={
            "entity_id": "sensor.home_power",
            "pv_entity_id": None,
            "horizon_hours": 12,
            "step_minutes": 60,
            "inference_backend": "onnx_int8",
            "use_demo": True,
        },
    )
    assert resp.status_code == 503
    assert "chronoscast[onnx]" in resp.json()["detail"]


def test_onnx_adapter_and_forecaster_reject_non_positive_prediction_length(
    synthetic_history_df: pd.DataFrame,
    offline_weather_df: pd.DataFrame,
) -> None:
    session = _MockOnnxForecastSession(horizon=12)
    adapter = OnnxQuantizedPipelineAdapter(session=session)
    df = synthetic_history_df.rename(columns={"value": "target"}).copy()
    df["item_id"] = "home_load"

    for bad_len in (0, -4):
        with pytest.raises(ValueError, match="prediction_length"):
            adapter.predict_df(df, prediction_length=bad_len)
        with pytest.raises(ValueError, match="prediction_length"):
            adapter.predict_df(df, prediction_length=bad_len, aggregation="sum")

    fc = ChronosForecaster(onnx_pipeline=adapter)
    with pytest.raises(ValueError, match="prediction_length"):
        fc.forecast(
            history_df=synthetic_history_df,
            weather_df=offline_weather_df,
            prediction_length=0,
            inference_backend="onnx_int8",
        )
