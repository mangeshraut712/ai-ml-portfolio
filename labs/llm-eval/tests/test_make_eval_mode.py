"""Exercise the public make targets without model calls or credentials."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[3]


@unittest.skipUnless(
    os.name == "posix" and shutil.which("make", path=os.defpath),
    "make entry-point test requires POSIX make and sh",
)
class MakeEvalModeTests(unittest.TestCase):
    def test_make_targets_select_their_own_mode(self):
        for target, incoming, expected in (
            ("lab-llm-eval", "1", "0"),
            ("verify-all", "1", "0"),
            ("run-llm-eval-ui", "1", "0"),
            ("lab-llm-eval-live", "0", "1"),
        ):
            with self.subTest(target=target), tempfile.TemporaryDirectory() as tmp:
                checkout = Path(tmp)
                shutil.copyfile(ROOT / "Makefile", checkout / "Makefile")
                sample = checkout / "sample_data/sample_audio/sample_001.wav"
                sample.parent.mkdir(parents=True)
                sample.touch()
                runner = checkout / ".venv/bin/python"
                runner.parent.mkdir(parents=True)
                runner.write_text(
                    '#!/bin/sh\n'
                    'if [ "$1" = "labs/llm-eval/src/run_lab.py" ]; then\n'
                    '    printf "runner mode: %s\\n" "$EVAL_LIVE"\n'
                    'fi\n',
                    encoding="utf-8",
                )
                runner.chmod(0o755)
                result = subprocess.run(
                    ["make", target], cwd=checkout, capture_output=True, text=True,
                    env={"PATH": os.defpath, "EVAL_LIVE": incoming}, timeout=15,
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                modes = [line for line in result.stdout.splitlines()
                         if line.startswith("runner mode:")]
                self.assertEqual(modes, [f"runner mode: {expected}"])
