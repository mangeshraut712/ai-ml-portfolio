"""Effective backend when a loaded model cannot produce usable frames."""

import sys
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest


@pytest.mark.parametrize("failure,reason", [
    ([np.ones(3)], "frame_count_mismatch"),
    (RuntimeError("internal runtime details"), "inference_error"),
])
def test_backend_follows_each_clip_and_retries_session(monkeypatch, failure, reason):
    monkeypatch.setattr(sys, "path", [str(Path(__file__).parent), *sys.path])
    from neural_vad import NeuralVADEngine

    runtime = Mock()
    session = runtime.InferenceSession.return_value
    session.get_inputs.return_value = [Mock()]
    session.run.side_effect = [[np.ones(4)], failure, [np.ones(4)]]
    monkeypatch.setitem(sys.modules, "onnxruntime", runtime)
    engine = NeuralVADEngine(onnx_model=__file__)
    audio = np.zeros(4 * 480, dtype=np.float32)
    results = []
    for expected in (1, 0, 1):
        flags = engine.detect_speech_raw(audio, 16000)
        np.testing.assert_array_equal(flags, np.full(4, expected))
        results.append((engine.backend_name, getattr(engine, "fallback_reason", None)))
    assert results == [("onnx", None), ("energy", reason), ("onnx", None)]
    runtime.InferenceSession.assert_called_once()
    assert session.run.call_count == 3


def test_default_energy_is_not_a_runtime_failure(monkeypatch):
    monkeypatch.setattr(sys, "path", [str(Path(__file__).parent), *sys.path])
    from neural_vad import NeuralVADEngine

    engine = NeuralVADEngine()
    engine.detect_speech(np.zeros(480), 16000)
    assert engine.backend_name == "energy"
    assert engine.fallback_reason is None
