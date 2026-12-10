"""Tests for LocalTextTranslator deterministic rules, caching, and Ollama fallback."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import numpy as np
import pandas as pd
import pytest
from chronos.chronos3.text import ForecastTexts

from chronoscast.translator import LocalTextTranslator


class _MockOllamaServer:
    """Local HTTP server mocking Ollama /api/chat tool calling or HTTP errors."""

    def __init__(self, *, fail_status: int | None = None, sentence: str | None = None) -> None:
        self.fail_status = fail_status
        self.sentence = sentence or (
            "a temporary upward level shift, occurring at 6 steps into the forecast window, "
            "returning to the previous baseline 12 steps into the forecast window, reaching 4.5."
        )
        self.calls: list[dict[str, Any]] = []
        parent = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length).decode("utf-8") if length else "{}"
                parent.calls.append({"path": self.path, "body": json.loads(raw)})

                if parent.fail_status is not None:
                    err = json.dumps({"error": "simulated failure"}).encode("utf-8")
                    self.send_response(parent.fail_status)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(err)))
                    self.end_headers()
                    self.wfile.write(err)
                    return

                tool_args = {
                    "per_variate": [
                        {
                            "variate": "target",
                            "statements": [
                                {
                                    "sentence": parent.sentence,
                                    "type": "level_shift",
                                    "direction": "up",
                                    "source": "text",
                                    "confidence": "high",
                                    "anchor": {
                                        "kind": "span",
                                        "episodes": [
                                            {
                                                "start_step": 6,
                                                "end_step": 11,
                                                "start_date": None,
                                                "end_date": None,
                                            }
                                        ],
                                    },
                                }
                            ],
                        }
                    ]
                }
                reply = {
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "function": {
                                    "name": "forecast_text",
                                    "arguments": tool_args,
                                }
                            }
                        ],
                    }
                }
                encoded = json.dumps(reply).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(encoded)))
                self.end_headers()
                self.wfile.write(encoded)

            def log_message(self, format: str, *args: object) -> None:  # noqa: A002
                return

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    @property
    def base_url(self) -> str:
        host, port = self._server.server_address
        return f"http://{host}:{port}"

    def __enter__(self) -> _MockOllamaServer:
        self._thread.start()
        return self

    def __exit__(self, *_: object) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=2.0)


def test_empty_text_returns_none_and_empty_records(synthetic_history_df: pd.DataFrame) -> None:
    translator = LocalTextTranslator()
    texts, records = translator.translate_household(
        df=synthetic_history_df,
        future_df=None,
        scenario_text="   ",
        calendar_events=[],
        prediction_length=48,
    )
    assert texts is None
    assert records == []


@pytest.mark.parametrize(
    "scenario,expected_direction_word",
    [
        ("Hosting 6 guests Sat-Sun", "positive"),
        ("EV charging overnight for 5 hours", "positive"),
        ("Away on vacation for 48 hours", "negative"),
    ],
)
def test_deterministic_household_scenarios_pass_check_window(
    synthetic_history_df: pd.DataFrame,
    scenario: str,
    expected_direction_word: str,
) -> None:
    translator = LocalTextTranslator()
    texts, records = translator.translate_household(
        df=synthetic_history_df,
        future_df=None,
        scenario_text=scenario,
        calendar_events=[],
        prediction_length=48,
        item_id="home_load",
        target="target",
        freq="1h",
    )
    assert isinstance(texts, ForecastTexts)
    assert len(records) >= 1
    assert expected_direction_word in records[0].sentence

    cutoff = pd.Timestamp(synthetic_history_df["timestamp"].iloc[-1])
    texts.check_window(
        freq="1h",
        prediction_length=48,
        item_ids=np.array(["home_load"]),
        cutoffs=np.array([cutoff]),
    )


def test_disk_json_cache_save_and_reload(
    synthetic_history_df: pd.DataFrame, tmp_path
) -> None:
    translator = LocalTextTranslator()
    texts1, records1 = translator.translate_household(
        df=synthetic_history_df,
        future_df=None,
        scenario_text="Hosting 6 guests Sat-Sun; EV charging Saturday night",
        calendar_events=["Family dinner Sunday"],
        prediction_length=48,
        cache_dir=tmp_path,
    )
    assert texts1 is not None
    assert len(records1) >= 2

    cache_files = list(tmp_path.glob("texts_*.json"))
    assert len(cache_files) == 1

    loaded_direct = ForecastTexts.load(cache_files[0])
    assert loaded_direct.items["home_load"].cutoff == texts1.items["home_load"].cutoff
    assert len(loaded_direct.items["home_load"].statements) == len(
        texts1.items["home_load"].statements
    )

    texts2, records2 = translator.translate_household(
        df=synthetic_history_df,
        future_df=None,
        scenario_text="Hosting 6 guests Sat-Sun; EV charging Saturday night",
        calendar_events=["Family dinner Sunday"],
        prediction_length=48,
        cache_dir=tmp_path,
    )
    assert texts2 is not None
    assert records2 == records1


def test_mocked_ollama_success_and_http_error_fallback(
    synthetic_history_df: pd.DataFrame, tmp_path
) -> None:
    cutoff = pd.Timestamp(synthetic_history_df["timestamp"].iloc[-1])

    with _MockOllamaServer() as srv:
        translator = LocalTextTranslator(ollama_url=srv.base_url, ollama_model="llama3.2")
        texts, records = translator.translate_household(
            df=synthetic_history_df,
            future_df=None,
            scenario_text="EV charging for 6 hours starting in 6 hours",
            calendar_events=[],
            prediction_length=48,
            cache_dir=tmp_path / "ollama_ok",
        )
    assert len(srv.calls) == 1
    assert srv.calls[0]["path"] == "/api/chat"
    assert texts is not None
    assert len(records) == 1
    assert "4.5" in records[0].sentence
    texts.check_window(
        freq="1h",
        prediction_length=48,
        item_ids=np.array(["home_load"]),
        cutoffs=np.array([cutoff]),
    )

    with _MockOllamaServer(fail_status=500) as err_srv:
        translator_err = LocalTextTranslator(
            ollama_url=err_srv.base_url, ollama_model="llama3.2", max_attempts=1
        )
        texts_fb, records_fb = translator_err.translate_household(
            df=synthetic_history_df,
            future_df=None,
            scenario_text="Away on vacation for 48 hours",
            calendar_events=[],
            prediction_length=48,
            cache_dir=tmp_path / "ollama_err",
        )
    assert len(err_srv.calls) >= 1
    assert texts_fb is not None
    assert len(records_fb) == 1
    assert "negative" in records_fb[0].sentence


def test_multi_clause_guests_and_ev_charging_emits_two_valid_statements(
    synthetic_history_df: pd.DataFrame,
) -> None:
    translator = LocalTextTranslator()
    scenario = "Hosting 6 guests Sat-Sun + EV charging Saturday night"
    texts, records = translator.translate_household(
        df=synthetic_history_df,
        future_df=None,
        scenario_text=scenario,
        calendar_events=[],
        prediction_length=48,
        item_id="home_load",
        target="target",
        freq="1h",
    )
    assert isinstance(texts, ForecastTexts)
    assert len(records) == 2

    labels = [rec.label for rec in records]
    assert any("Guests" in lbl for lbl in labels)
    assert any("EV Charging" in lbl for lbl in labels)
    assert all(rec.explanation for rec in records)
    assert len({rec.sentence for rec in records}) == 2
    assert all(rec.episodes for rec in records)

    cutoff = pd.Timestamp(synthetic_history_df["timestamp"].iloc[-1])
    texts.check_window(
        freq="1h",
        prediction_length=48,
        item_ids=np.array(["home_load"]),
        cutoffs=np.array([cutoff]),
    )


def test_explicit_kw_and_duration_parsing(synthetic_history_df: pd.DataFrame) -> None:
    translator = LocalTextTranslator()
    texts, records = translator.translate_household(
        df=synthetic_history_df,
        future_df=None,
        scenario_text="7kW EV charging tonight from 23:00 for 6h",
        calendar_events=[],
        prediction_length=48,
        item_id="home_load",
        target="target",
        freq="1h",
    )
    assert isinstance(texts, ForecastTexts)
    assert len(records) == 1
    assert "EV Charging" in records[0].label
    assert "7 kW" in records[0].label
    start_step, end_step = records[0].episodes[0]
    assert (end_step - start_step + 1) == 6

    cutoff = pd.Timestamp(synthetic_history_df["timestamp"].iloc[-1])
    texts.check_window(
        freq="1h",
        prediction_length=48,
        item_ids=np.array(["home_load"]),
        cutoffs=np.array([cutoff]),
    )
