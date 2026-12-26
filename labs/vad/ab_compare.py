#!/usr/bin/env python3
"""Quick WebRTC vs neural VAD A/B on one or more WAVs.

FULL_PASS / challenge_pass.py is unchanged and still uses WebRTC only.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from pipeline import VADPipeline, VADResult  # noqa: E402


def frame_agreement(wr: VADResult, nr: VADResult) -> tuple[int, float | None]:
    """Compare the shared frames, reserving zero for complete disagreement."""
    n = min(len(wr.speech_flags), len(nr.speech_flags))
    if not n:
        return 0, None
    return n, float((wr.speech_flags[:n] == nr.speech_flags[:n]).mean())


def format_agreement(value: float | None) -> str:
    return "N/A" if value is None else f"{value:.3f}"


def compare_file(
    path: Path,
    aggressiveness: int = 2,
    frame_ms: int = 30,
    denoise: bool = True,
    *,
    agreement_digits: int = 4,
) -> dict:
    webrtc = VADPipeline(aggressiveness=aggressiveness, backend="webrtc")
    neural = VADPipeline(aggressiveness=aggressiveness, backend="neural")
    wr = webrtc.process_file(str(path), frame_duration_ms=frame_ms, denoise=denoise)
    nr = neural.process_file(str(path), frame_duration_ms=frame_ms, denoise=denoise)
    n, agree = frame_agreement(wr, nr)
    return {
        "file": str(path),
        "webrtc_speech_pct": round(wr.speech_ratio * 100, 2),
        "neural_speech_pct": round(nr.speech_ratio * 100, 2),
        "neural_backend": getattr(neural.vad_engine, "backend_name", "energy"),
        "frame_agreement": round(agree, agreement_digits) if agree is not None else None,
        "frames": n,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="WebRTC vs neural VAD A/B")
    parser.add_argument("audio_files", nargs="+", type=Path)
    parser.add_argument("--aggressiveness", type=int, default=2, choices=[0, 1, 2, 3])
    parser.add_argument("--frame-ms", type=int, default=30, choices=[10, 20, 30])
    parser.add_argument("--no-denoise", action="store_true")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    rows = []
    for path in args.audio_files:
        if not path.exists():
            print(f"missing: {path}", file=sys.stderr)
            return 1
        rows.append(
            compare_file(
                path,
                aggressiveness=args.aggressiveness,
                frame_ms=args.frame_ms,
                denoise=not args.no_denoise,
                agreement_digits=4 if args.json else 3,
            )
        )

    if args.json:
        print(json.dumps(rows, indent=2))
    else:
        print("file | webrtc% | neural% | agreement")
        for r in rows:
            print(
                f"{Path(r['file']).name} | {r['webrtc_speech_pct']:.1f} | "
                f"{r['neural_speech_pct']:.1f} | {format_agreement(r['frame_agreement'])}"
            )
        print(
            "\nNote: neural is experimental A/B; "
            "WebRTC aggressiveness=2 remains the FULL_PASS gate."
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
