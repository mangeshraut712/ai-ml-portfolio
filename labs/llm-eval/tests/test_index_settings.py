import shutil
import sys
from pathlib import Path

import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import run_lab


@pytest.mark.parametrize(
    "key,value",
    [("chunk_size", 5), ("chunk_overlap", 0), ("embedder", "unsupported")],
)
def test_unsupported_index_settings_fail_before_ingest(tmp_path, monkeypatch, key, value):
    configs = shutil.copytree(run_lab.CONFIG_DIR, tmp_path / "configs")
    path = configs / "experiments" / "baseline_rag.yaml"
    settings = yaml.safe_load(path.read_text())
    settings[key] = value
    path.write_text(yaml.safe_dump(settings))
    monkeypatch.setattr(run_lab, "CONFIG_DIR", configs)
    monkeypatch.setattr(run_lab, "load_corpus", lambda _: pytest.fail("unexpected corpus load"))

    with pytest.raises(ValueError, match=key):
        run_lab.main()


@pytest.mark.parametrize("top_k,rerank_k", [
    (2, 5), (5.9, 3), (5, 2.5), (True, True), (5, False), (12, 11), (5, 0),
])
def test_invalid_depths_fail_before_indexing(tmp_path, monkeypatch, top_k, rerank_k):
    configs = shutil.copytree(run_lab.CONFIG_DIR, tmp_path / "configs")
    path = configs / "experiments" / "baseline_rag.yaml"
    settings = yaml.safe_load(path.read_text())
    settings.update(top_k=top_k, rerank_k=rerank_k)
    path.write_text(yaml.safe_dump(settings))
    monkeypatch.setattr(run_lab, "CONFIG_DIR", configs)
    monkeypatch.setattr(run_lab, "TfidfRetriever", lambda _: pytest.fail("unexpected indexing"))

    with pytest.raises(ValueError, match="rerank_k.*top_k"):
        run_lab.main()
