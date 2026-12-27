"""Measure raw WebRTC decision time on sequential mono PCM frames."""

import argparse
import json
import time

import numpy as np
import soundfile as sf

from vad_engine import WebRTCVADEngine


def benchmark(path, frame_ms=30):
    engine = WebRTCVADEngine(aggressiveness=2)
    times = []
    with sf.SoundFile(path) as audio:
        if audio.channels != 1 or audio.samplerate not in engine.VALID_SAMPLE_RATES:
            raise ValueError("Use mono audio at 8, 16, 32 or 48 kHz")
        if frame_ms not in engine.VALID_FRAME_MS:
            raise ValueError("Use 10, 20 or 30 ms frames")
        size = audio.samplerate * frame_ms // 1000
        # libsndfile does not scale floating-point WAVs when reading as int16.
        floating = audio.subtype in {"FLOAT", "DOUBLE"}
        dtype = "float32" if floating else "int16"
        for block in audio.blocks(blocksize=size, dtype=dtype):
            if len(block) < size:
                break
            if floating:
                block = np.clip(np.rint(block * 32768), -32768, 32767).astype(np.int16)
            pcm = block.tobytes()
            start = time.perf_counter_ns()
            engine.vad.is_speech(pcm, audio.samplerate)
            times.append((time.perf_counter_ns() - start) / 1e6)
        if not times:
            raise ValueError("Audio is shorter than one frame")
        return {
            "frame_ms": frame_ms,
            "frames": len(times),
            "trailing_samples": len(audio) % size,
            "decision_p50_ms": float(np.median(times)),
            "decision_p95_ms": float(np.percentile(times, 95)),
            "over_budget": sum(t > frame_ms for t in times),
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path")
    parser.add_argument("--frame-ms", type=int, choices=[10, 20, 30], default=30)
    args = parser.parse_args()
    print(json.dumps(benchmark(args.path, args.frame_ms), indent=2))
