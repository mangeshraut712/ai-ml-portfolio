from pathlib import Path
import runpy
import sys
from unittest.mock import Mock

import matplotlib.pyplot as plt
import numpy as np
import pytest


@pytest.mark.parametrize("values", [[1], [1, 1, 0, 0], [0, 1, 1, 0], [0, 0, 1, 1], [1, 0, 1]])
def test_speech_band_matches_segment_table(values, monkeypatch):
    app = Path(__file__).with_name("streamlit_app.py")
    monkeypatch.setattr(sys, "path", [str(app.parent), *sys.path])
    monkeypatch.setitem(sys.modules, "streamlit", Mock())
    plot = runpy.run_path(str(app))["plot_timeline"]
    from postprocess import flags_to_segments

    flags = np.array(values)
    fig = plot(np.zeros(len(flags) * 480), 16000, flags, 30, "test")
    try:
        paths = fig.axes[1].collections[0].get_paths()
        intervals = flags_to_segments(flags, 30)
        for t in np.arange(0.005, len(flags) * 0.03 + 0.01, 0.01):
            shaded = any(path.contains_point((t, 0.5)) for path in paths)
            assert shaded == any(start <= t < end for start, end in intervals)
    finally:
        plt.close(fig)
