import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from compare_rankings import compare, score


def test_both_methods_score_only_visible_results():
    assert score(["b"], ["a", "b"], 1) == {"Recall": 0, "MRR": 0, "nDCG": 0}
    assert score(["b"], ["a", "b"], 2)["MRR"] == 0.5
    with pytest.raises(ValueError):
        compare(6, candidates=5)


def test_fusion_only_reorders_the_shared_pool():
    pool = compare(5)
    top = compare(3)
    assert len(pool) == len(top) > 0
    for full, short in zip(pool, top):
        assert full["id"] == short["id"]
        assert sorted(full["TF-IDF"]) == sorted(full["Fusion"])
        for key in ("TF-IDF", "Fusion"):
            assert short[key] == full[key][:3]


def test_tied_recall_has_no_direction_indicator():
    from streamlit.testing.v1 import AppTest
    app = AppTest.from_file(
        str(Path(__file__).resolve().parents[1] / "ui" / "streamlit_app.py"),
        default_timeout=30,
    ).run()
    assert not app.exception
    app.slider[0].set_value(5).run()
    assert not app.exception
    card = next(metric for metric in app.metric if metric.label == "Fusion Recall@5")
    assert not card.delta
