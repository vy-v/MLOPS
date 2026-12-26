import sys
import types
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from preprocessing import clean_ml, stopword_set  # noqa: E402
from tracking import data_md5, resolve_uri  # noqa: E402
from utils import compute_metrics  # noqa: E402

CFG = {"lowercase": True, "remove_links": True, "remove_non_alpha": True,
       "remove_stopwords": False, "lemmatize": False, "min_token_length": 2}


def test_clean_ml_removes_links_digits_and_short_tokens():
    assert clean_ml(["See http://x.com/a NOW, 42 a b!"], CFG, []) == ["see now"]


def test_unreachable_server_uses_fallback(monkeypatch):
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    cfg = {"uri": "http://127.0.0.1:1", "fallback_uri": "file:./mlruns", "timeout": 1}
    assert resolve_uri(cfg) == "file:./mlruns"


def test_data_md5_detects_untracked_change(tmp_path):
    raw = tmp_path / "d.csv"
    raw.write_text("a")
    (tmp_path / "d.csv.dvc").write_text("outs:\n- md5: 0cc175b9c0f1b6a831c399e269772661\n")
    assert data_md5(raw)[1]
    raw.write_text("b")
    assert not data_md5(raw)[1]


def test_metrics():
    assert compute_metrics(["a", "b"], ["a", "b"]) == {"accuracy": 1.0, "macro_f1": 1.0}


@pytest.mark.parametrize("text,label", [("   ", "sport"), ("ok", "weather"), (None, "tech")])
def test_schema_rejects_bad_rows(text, label):
    pa = pytest.importorskip("pandera")
    from validate import build_schema

    schema = build_schema("text", "category", ["sport", "tech"])
    with pytest.raises(pa.errors.SchemaErrors):
        schema.validate(pd.DataFrame({"text": [text], "category": [label]}), lazy=True)


def test_unquoted_no_is_still_kept(monkeypatch):
    fake = types.SimpleNamespace(stopwords=types.SimpleNamespace(words=lambda _: ["no", "the"]))
    monkeypatch.setitem(sys.modules, "nltk.corpus", fake)
    assert stopword_set([False]) == {"the"}
