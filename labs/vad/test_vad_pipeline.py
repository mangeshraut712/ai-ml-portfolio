"""Full test suite for the Sarvam VAD interview challenge pipeline."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

CHALLENGE_DIR = Path(__file__).resolve().parent
REPO_ROOT = CHALLENGE_DIR.parents[1]
SAMPLE = REPO_ROOT / "sample_data" / "sample_audio" / "sample_001.wav"
GT_PATH = REPO_ROOT / "sample_data" / "vad_labeled" / "ground_truth.json"

sys.path.insert(0, str(CHALLENGE_DIR))

import ab_compare  # noqa: E402
import evaluate_against_labels as evaluation  # noqa: E402
import main as vad_cli  # noqa: E402
from denoiser import AudioDenoiser  # noqa: E402
from metrics import energy_reference_flags, frame_metrics  # noqa: E402
from pipeline import VADPipeline  # noqa: E402
from postprocess import apply_hangover, segments_to_flags  # noqa: E402
from vad_engine import WebRTCVADEngine  # noqa: E402


def test_prior_recording_does_not_change_silence(tmp_path, monkeypatch, capsys):
    import evaluate_dataset

    def report():
        monkeypatch.setattr(sys, "argv", [
            "evaluate_dataset", "--audio-dir", str(tmp_path), "--no-denoise", "--json"
        ])
        assert evaluate_dataset.main() == 0
        rows = json.loads(capsys.readouterr().out)["files"]
        return next(row for row in rows if row["file"] == "b.wav")

    sf.write(tmp_path / "b.wav", np.zeros(16000), 16000)
    isolated = report()
    burst = np.random.default_rng(7).uniform(-0.7, 0.7, 16000)
    sf.write(tmp_path / "a.wav", burst, 16000)
    paired = report()
    assert paired["speech_percentage"] == isolated["speech_percentage"] == 0
    assert paired["segments"] == isolated["segments"]


@pytest.mark.skipif(not SAMPLE.exists(), reason="Run make fetch-vad-samples first")
def test_pipeline_detects_speech_on_sample():
    result = VADPipeline(aggressiveness=2).process_file(str(SAMPLE))
    assert result.sample_rate == 16000
    assert len(result.speech_flags) > 0
    assert result.speech_ratio > 0.1
    assert result.speech_segments
    assert result.frame_complete
    assert result.frames_classified == result.expected_frames


@pytest.mark.skipif(not SAMPLE.exists(), reason="Run make fetch-vad-samples first")
def test_sample_001_classifies_all_frames():
    """Every expected 30 ms frame is classified (e.g. 258/258)."""
    result = VADPipeline(aggressiveness=2).process_file(str(SAMPLE))
    assert result.expected_frames >= 250
    assert result.frames_classified == result.expected_frames
    assert result.frame_complete is True


@pytest.mark.parametrize("n_fft", [440, 441, 512, 513])
def test_zero_attenuation_preserves_waveform(n_fft):
    """Odd and even FFT lengths can share a bin count but not an inverse."""
    audio = np.random.default_rng(42).normal(0, 0.05, 22050).astype(np.float32)
    denoiser = AudioDenoiser(sr=22050, n_fft=n_fft, hop_length=110)

    reconstructed = denoiser.remove_noise_array(audio, prop_decrease=0)

    np.testing.assert_allclose(reconstructed, audio, atol=1e-7, rtol=1e-6)


@pytest.mark.parametrize("group, metric, threshold", [
    ("exact_clean", "mean_f1", 0.92),
    ("exact_clean", "mean_accuracy", 0.90),
    ("exact_clean", "min_f1", 0.90),
    ("exact_noisy", "mean_f1", 0.75),
    ("soft", "mean_f1", 0.78),
])
def test_gate_uses_unrounded_scores(group, metric, threshold, tmp_path, monkeypatch, capsys):
    import challenge_pass as gate

    batch = dict(files=50, mean_speech_pct=80, steady_p95_latency_ms=10,
                 steady_mean_rtf=0.01, frame_complete_rate=1,
                 sample_001=dict(expected_frames=258, frames_classified=258,
                                 speech_pct=80, frame_complete=True))
    path = tmp_path / "labels.json"
    monkeypatch.setattr(gate, "GT_PATH", path)
    monkeypatch.setattr(gate, "ensure_ground_truth", lambda: None)
    monkeypatch.setattr(gate, "evaluate_record", lambda pipeline, rec, hangover: rec)
    monkeypatch.setattr(gate, "batch_sanity", lambda pipeline: batch)
    monkeypatch.setattr(gate, "run_pytest", lambda: (True, "fixture"))
    monkeypatch.setattr(sys, "argv", ["challenge_pass.py", "--json"])
    for value in [threshold, threshold - 0.00004]:
        rows = []
        for name in ["exact_clean", "exact_noisy", "soft"]:
            row = dict(label_type="energy_reference" if name == "soft" else "exact",
                       snr_db=10 if name == "exact_noisy" else None,
                       f1=1.0, precision=1.0, recall=1.0, accuracy=1.0,
                       frame_complete=True, frames_scored=100)
            if name == group:
                row["accuracy" if metric == "mean_accuracy" else "f1"] = value
            rows.append(row)
        if metric == "min_f1":
            rows.append(dict(rows[0], f1=1.0))
        path.write_text(json.dumps({"records": rows}))
        code = gate.main()
        report = json.loads(capsys.readouterr().out)
        check = next(c for c in report["checks"] if c["name"] == f"{group}_{metric}")
        assert check["pass"] == (value >= threshold)
        assert check["value"] == value
        assert code == int(value < threshold)


def test_vad_on_synthetic_tone_plus_silence(tmp_path: Path):
    sr = 16000
    silence = np.zeros(sr, dtype=np.float32)
    rng = np.random.default_rng(0)
    burst = (rng.normal(0, 0.2, sr).astype(np.float32) * np.hanning(sr)).astype(
        np.float32
    )
    audio = np.concatenate([silence, burst, silence])
    path = tmp_path / "synthetic.wav"
    sf.write(path, audio, sr, subtype="PCM_16")

    clean, out_sr = AudioDenoiser(sr=sr).remove_noise(str(path))
    assert out_sr == sr
    assert float(np.max(np.abs(clean))) > 0.01

    flags = WebRTCVADEngine(aggressiveness=1).detect_speech(clean, sr)
    assert flags.sum() > 0


@pytest.mark.parametrize("interval", [(-0.09, -0.03), (0.04, 0.04), (0.05, 0.04), (0.15, 0.2)])
def test_empty_intersections_do_not_mark_frames(interval):
    flags = segments_to_flags([interval], n_frames=5, frame_duration_ms=30)
    assert not flags.any()


def test_partial_intersections_keep_only_overlapping_frames():
    segments = [(-0.03, 0.03), (0.04, 0.04), (0.14, 0.21)]
    np.testing.assert_array_equal(segments_to_flags(segments, 5), [1, 0, 0, 0, 1])


def test_hangover_fills_short_gaps():
    flags = np.array([1, 1, 0, 1, 1, 0, 0, 0, 1, 1], dtype=np.int8)
    out = apply_hangover(
        flags, pad_speech_frames=0, fill_gap_frames=2, min_speech_frames=1
    )
    assert out[2] == 1  # gap filled


def test_frame_metrics_perfect():
    y = np.array([1, 1, 0, 0, 1], dtype=np.int8)
    m = frame_metrics(y, y)
    assert m.f1 == 1.0
    assert m.accuracy == 1.0
    assert m.frames == 5


def _score_flags(flags):
    result = SimpleNamespace(
        speech_flags=np.array([1, 0, 1, 0]),
        expected_frames=4,
        frames_classified=4,
        frame_complete=True,
    )
    pipeline = SimpleNamespace(process_file=lambda *args, **kwargs: result)
    record = dict(id="clip", path="clip.wav", frame_ms=30, split="synthetic",
                  label_type="exact", flags=flags)
    return evaluation.evaluate_record(pipeline, record, hangover=True)


@pytest.mark.parametrize("size", [1, 2, 6])
def test_incomplete_coverage_reports_record_and_lengths(size):
    with pytest.raises(ValueError, match=rf"clip.*{size}.*4"):
        _score_flags([1] * size)


@pytest.mark.parametrize("size", [3, 4, 5])
def test_single_frame_tail_tolerance(size):
    row = _score_flags([1, 0, 1, 0, 1][:size])
    assert row["frames_scored"] == min(size, 4)
    assert row["f1"] == 1
    assert sum(row[key] for key in ("tp", "fp", "tn", "fn")) == row["frames_scored"]


@pytest.mark.parametrize("bad", [-1, 2, 0.75, 256, np.nan])
def test_invalid_labels_cannot_be_cast_or_trimmed_away(bad):
    with pytest.raises(ValueError, match="clip"):
        _score_flags([1, 0, 1, 0, bad])
    with pytest.raises(ValueError):
        frame_metrics(np.array([bad]), np.array([0]))
    with pytest.raises(ValueError):
        frame_metrics(np.array([0]), np.array([bad]))


def test_segments_roundtrip():
    segments = [(0.5, 1.5), (2.0, 3.0)]
    flags = segments_to_flags(segments, n_frames=100, frame_duration_ms=30)
    assert flags.sum() > 0
    assert flags[0] == 0


@pytest.mark.parametrize(
    "metrics_ok, skip, tests_ok, expected",
    [
        (True, True, False, "INCOMPLETE"),
        (False, True, False, "FAIL"),
        (True, False, False, "FAIL"),
        (True, False, True, "FULL_PASS"),
        (False, False, True, "FAIL"),
    ],
)
def test_required_pytest_status(monkeypatch, metrics_ok, skip, tests_ok, expected):
    from unittest.mock import Mock

    import challenge_pass

    run = Mock(return_value=(tests_ok, "test summary"))
    monkeypatch.setattr(challenge_pass, "run_pytest", run)
    checks = [{"name": "metric", "pass": metrics_ok}]
    assert challenge_pass._finish_checks(checks, skip_pytest=skip) == expected
    assert run.call_count == (0 if skip else 1)
    assert checks[-1]["name"] == "pytest"
    assert checks[-1]["pass"] is (not skip and tests_ok)
    if skip:
        assert "skipped" in checks[-1]["value"]


def test_segments_to_flags_boundary_aligned_end_does_not_spill():
    # Frame 30 covers [0.90, 0.93) s and lies outside [0.0, 0.9);
    # 0.9 / 0.03 == 30.000000000000004 in float64.
    flags = segments_to_flags([(0.0, 0.9)], n_frames=40, frame_duration_ms=30)
    assert flags[:30].tolist() == [1] * 30
    assert flags[30] == 0
    # The shipped synthetic clips end their last segment at 7.2 s (frame 240).
    flags = segments_to_flags([(6.0, 7.2)], n_frames=250, frame_duration_ms=30)
    assert flags.sum() == 40
    assert flags[200] == 1 and flags[239] == 1 and flags[240] == 0


def test_pcm_energy_matches_normalized_waveform():
    audio = np.zeros(4800, dtype=np.int16)
    audio[1440:3360] = np.tile([8192, -8192], 960)
    expected = [0] * 3 + [1] * 4 + [0] * 3
    for samples in (audio, audio.astype(np.float32) / 32768):
        np.testing.assert_array_equal(energy_reference_flags(samples, 16000), expected)


@pytest.mark.parametrize("subtype", ["PCM_16", "FLOAT", "DOUBLE"])
def test_benchmark_preserves_signal_amplitude(tmp_path, monkeypatch, subtype):
    from frame_benchmark import benchmark
    from vad_engine import webrtcvad

    observed = []
    original = webrtcvad.Vad.is_speech

    def capture(self, frame, rate):
        observed.append(np.frombuffer(frame, dtype=np.int16))
        return original(self, frame, rate)

    monkeypatch.setattr(webrtcvad.Vad, "is_speech", capture)
    path = tmp_path / "signal.wav"
    audio = np.tile([0.25, -0.25], 481)
    sf.write(path, audio, 16000, subtype=subtype)
    report = benchmark(path)
    assert report["frames"] == 2
    assert report["trailing_samples"] == 2
    np.testing.assert_allclose(np.concatenate(observed), audio[:960] * 32768, atol=1)


def test_energy_reference_flags_shape():
    sr = 16000
    audio = np.zeros(sr * 2, dtype=np.float32)
    audio[sr : sr + sr // 2] = 0.2
    flags = energy_reference_flags(audio, sr, frame_duration_ms=30)
    assert len(flags) == (2 * sr) // int(sr * 0.03)
    assert flags.sum() > 0


@pytest.mark.skipif(not SAMPLE.exists(), reason="Run make fetch-vad-samples first")
def test_exact_synthetic_f1_gate(tmp_path: Path):
    """Build one exact-labeled clip and require strong F1."""
    y, _ = __import__("librosa").load(SAMPLE, sr=16000, mono=True)
    speech = y[: int(1.5 * 16000)]
    silence = np.zeros(int(0.6 * 16000), dtype=np.float32)
    audio = np.concatenate(
        [silence, speech, silence, speech[: int(1.0 * 16000)], silence]
    )
    path = tmp_path / "exact.wav"
    sf.write(path, audio, 16000, subtype="PCM_16")

    segments = [(0.6, 2.1), (2.7, 3.7)]
    frame_ms = 30
    n_frames = len(audio) // int(16000 * frame_ms / 1000)
    y_true = segments_to_flags(segments, n_frames, frame_ms)

    result = VADPipeline(aggressiveness=2).process_file(str(path), hangover=True)
    n = min(len(y_true), len(result.speech_flags))
    m = frame_metrics(y_true[:n], result.speech_flags[:n])
    assert m.f1 >= 0.85, m
    assert result.frame_complete


@pytest.mark.skipif(not GT_PATH.exists(), reason="Run build_labeled_benchmark.py first")
def test_ground_truth_manifest_valid():
    manifest = json.loads(GT_PATH.read_text())
    assert manifest["n_synthetic_exact"] >= 10
    assert manifest["n_sample_soft"] >= 50
    for rec in manifest["records"][:3]:
        assert len(rec["flags"]) == rec["n_frames"]


@pytest.mark.parametrize("denoise", [False, True])
@pytest.mark.parametrize("subtype", ["FLOAT", "PCM_16"])
def test_samples_by_channels_matches_file(tmp_path, denoise, monkeypatch, subtype):
    signal = np.sin(2 * np.pi * 400 * np.arange(16000) / 16000).astype(np.float32)
    stereo = np.column_stack((signal * 0.5, signal * -0.25))
    path = tmp_path / "stereo.wav"
    if subtype == "PCM_16":
        stereo = np.rint(stereo * 32768).astype(np.int16)
    sf.write(path, stereo, 16000, subtype=subtype)
    expected = VADPipeline().process_file(str(path), frame_duration_ms=10, denoise=denoise)
    pipeline = VADPipeline()
    original = pipeline.denoiser.remove_noise_array

    def check_mono(audio):
        assert audio.ndim == 1
        return original(audio)

    monkeypatch.setattr(pipeline.denoiser, "remove_noise_array", check_mono)
    result = pipeline.process_array(stereo, frame_duration_ms=10, denoise=denoise)
    assert result.frame_complete and result.frames_classified == 100
    np.testing.assert_allclose(result.clean_audio, expected.clean_audio, atol=1e-6)
    np.testing.assert_array_equal(result.speech_flags, expected.speech_flags)


def test_unsigned_pcm_is_centered_before_downmix():
    stereo = np.tile(np.array([[128, 128], [0, 0], [255, 255], [0, 128]], dtype=np.uint8), (1200, 1))
    result = VADPipeline().process_array(stereo, denoise=False)
    np.testing.assert_allclose(result.clean_audio, np.tile([0, -1, 127 / 128, -0.5], 1200))


@pytest.mark.parametrize(("shape", "message"), [
    ((160, 0), "at least one channel"),
    ((160, 2, 1), "3 dimensions"),
])
def test_invalid_waveform_layout(shape, message):
    with pytest.raises(ValueError, match=message):
        VADPipeline().process_array(np.zeros(shape), denoise=False)


def test_neural_vad_interface_matches_webrtc_grid():
    """Neural stub must classify the same frame grid as WebRTC (A/B-safe)."""
    from neural_vad import NeuralVADEngine
    from vad_engine import WebRTCVADEngine

    rng = np.random.default_rng(0)
    sr = 16000
    audio = rng.normal(0, 0.05, sr).astype(np.float32)
    # Add a loud mid segment to look like speech energy
    audio[sr // 3 : 2 * sr // 3] *= 8

    neural = NeuralVADEngine(aggressiveness=2)
    webrtc = WebRTCVADEngine(aggressiveness=2)
    n_flags = neural.detect_speech(audio, sr, frame_duration_ms=30, hangover=True)
    w_flags = webrtc.detect_speech(audio, sr, frame_duration_ms=30, hangover=True)
    assert len(n_flags) == len(w_flags)
    assert n_flags.dtype == np.int8 or n_flags.dtype == w_flags.dtype


def test_missing_ground_truth_hint_points_at_real_script(tmp_path, monkeypatch, capsys):
    import evaluate_against_labels

    missing = tmp_path / "ground_truth.json"
    argv = ["evaluate_against_labels.py", "--ground-truth", str(missing)]
    monkeypatch.setattr(sys, "argv", argv)
    assert evaluate_against_labels.main() == 1
    hint = capsys.readouterr().err.split("Run: python ", 1)[1].strip()
    assert (REPO_ROOT / hint).is_file(), hint


def test_frame_timing_counts_complete_frames_only(tmp_path):
    from frame_benchmark import benchmark

    path = tmp_path / "clip.wav"
    sf.write(path, np.zeros(961), 16000)
    report = benchmark(path)
    assert report["frames"] == 2 and report["trailing_samples"] == 1
    assert 0 <= report["decision_p50_ms"] <= report["decision_p95_ms"]
    assert benchmark(path, 10)["frames"] == 6
    sf.write(path, np.zeros(479), 16000)
    with pytest.raises(ValueError, match="shorter"):
        benchmark(path)
    sf.write(path, np.zeros((960, 2)), 16000)
    with pytest.raises(ValueError, match="mono"):
        benchmark(path)


@pytest.mark.parametrize("command", [vad_cli, ab_compare])
@pytest.mark.parametrize("samples, expected", [(479, None), (480, 1.0)])
def test_comparison_frame_boundary(command, samples, expected, tmp_path, capsys, monkeypatch):
    source = tmp_path / "silence.wav"
    sf.write(source, np.zeros(samples), 16000)
    args = [command.__name__, str(source), "--no-denoise"]
    if command is vad_cli:
        args.extend(["--backend", "compare"])
    monkeypatch.setattr(sys, "argv", args + ["--json"])
    assert command.main() == 0
    report = json.loads(capsys.readouterr().out)
    row = report if command is vad_cli else report[0]
    assert row["frame_agreement"] == expected
    assert row["frames"] == samples // 480
    monkeypatch.setattr(sys, "argv", args)
    assert command.main() == 0
    assert ("N/A" if expected is None else "1.000") in capsys.readouterr().out


@pytest.mark.parametrize("agreeing", [0, 4])
def test_compare_reuses_summary_results_for_agreement(agreeing, tmp_path, capsys, monkeypatch):
    source = tmp_path / "sample.wav"
    sf.write(source, np.zeros(19 * 480), 16000)
    process = VADPipeline.process_file
    calls = []

    def tracked(pipeline, *args, **kwargs):
        calls.append(pipeline.backend)
        result = process(pipeline, *args, **kwargs)
        if pipeline.backend == "neural":
            result.speech_flags[agreeing:] = True
            result.speech_ratio = float(result.speech_flags.mean())
        return result

    monkeypatch.setattr(VADPipeline, "process_file", tracked)
    monkeypatch.setattr(sys, "argv", ["main", str(source), "--backend", "compare", "--json"])
    assert vad_cli.main() == 0
    report = json.loads(capsys.readouterr().out)
    assert calls == ["webrtc", "neural"]
    assert report["webrtc"]["speech_frames"] == 0
    assert report["neural"]["speech_frames"] == 19 - agreeing
    # 4/19 rounds to 0.211 at three decimals and 0.2105 at four decimals.
    assert report["frame_agreement"] == round(agreeing / 19, 4)
    for command, options in [(vad_cli, ["--backend", "compare"]), (ab_compare, [])]:
        monkeypatch.setattr(sys, "argv", ["compare", str(source), *options])
        assert command.main() == 0
        assert f"{agreeing / 19:.3f}" in capsys.readouterr().out


def test_four_of_nineteen_agreement_json_and_text_rounding(tmp_path, capsys, monkeypatch):
    """JSON keeps 4/19 as 0.2105; both compare CLIs print 0.211 in text."""
    source = tmp_path / "sample.wav"
    sf.write(source, np.zeros(19 * 480), 16000)
    process = VADPipeline.process_file

    def tracked(pipeline, *args, **kwargs):
        result = process(pipeline, *args, **kwargs)
        if pipeline.backend == "neural":
            result.speech_flags[4:] = True
            result.speech_ratio = float(result.speech_flags.mean())
        return result

    monkeypatch.setattr(VADPipeline, "process_file", tracked)

    monkeypatch.setattr(sys, "argv", ["main", str(source), "--backend", "compare", "--json"])
    assert vad_cli.main() == 0
    assert json.loads(capsys.readouterr().out)["frame_agreement"] == 0.2105

    monkeypatch.setattr(sys, "argv", ["ab_compare", str(source), "--json"])
    assert ab_compare.main() == 0
    assert json.loads(capsys.readouterr().out)[0]["frame_agreement"] == 0.2105

    for command, options in [(vad_cli, ["--backend", "compare"]), (ab_compare, [])]:
        monkeypatch.setattr(sys, "argv", ["compare", str(source), *options])
        assert command.main() == 0
        text = capsys.readouterr().out
        assert "0.211" in text
        assert "0.210" not in text


@pytest.mark.parametrize("relative", [True, False])
def test_benchmark_manifest_paths_are_repo_relative(tmp_path, monkeypatch, relative):
    import build_labeled_benchmark as builder

    root = tmp_path / "project"
    samples = root / "samples"
    samples.mkdir(parents=True)
    for index in range(5):
        sf.write(samples / f"{index}.wav", np.zeros(32000), builder.SR)
    monkeypatch.setattr(builder, "REPO_ROOT", root)
    monkeypatch.setattr(builder, "SAMPLE_DIR", samples)
    monkeypatch.chdir(samples)
    output = Path("../results") if relative else root / "results"
    monkeypatch.setattr(sys, "argv", ["builder", "--out-dir", str(output), "--n-synthetic", "2"])

    assert builder.main() == 0
    records = json.loads((root / "results/ground_truth.json").read_text())["records"]
    assert len(records) == 7
    assert records[0]["path"] == str(Path("results/synthetic/synth_001.wav"))
    for record in records:
        assert not Path(record["path"]).is_absolute()
        assert (root / record["path"]).is_file()


def test_benchmark_rejects_unrepresentable_output_before_writing(tmp_path, monkeypatch, capsys):
    import build_labeled_benchmark as builder

    root = tmp_path / "project"
    root.mkdir()
    for index in range(5):
        sf.write(root / f"{index}.wav", np.zeros(32000), builder.SR)
    output = tmp_path / "outside"
    monkeypatch.setattr(builder, "REPO_ROOT", root)
    monkeypatch.setattr(builder, "SAMPLE_DIR", root)
    monkeypatch.setattr(sys, "argv", ["builder", "--out-dir", str(output), "--n-synthetic", "1"])
    with pytest.raises(SystemExit) as exc:
        builder.main()
    assert exc.value.code == 2
    assert "--out-dir" in capsys.readouterr().err
    assert not output.exists()
