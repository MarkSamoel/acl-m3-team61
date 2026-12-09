"""Phase 3 checks for embed.py.

The classifier LOGIC (tau, margin, OOS rule, caching) is tested with a small stand-in encoder
(character n-gram TF-IDF) so these tests run anywhere, even offline.
test_real_model_* runs only when the real all-MiniLM-L6-v2 model can be loaded (your laptop)."""
import numpy as np
import pytest
from sklearn.feature_extraction.text import TfidfVectorizer

import f1rag.intents.embed as E


class FakeEncoder:
    """Stand-in for SentenceTransformer.encode: TF-IDF fitted on the example phrasings."""
    def __init__(self):
        import yaml
        data = yaml.safe_load((E.HERE / "examples.yaml").read_text(encoding="utf-8"))
        self.vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5)).fit(
            [p for ps in data.values() for p in ps])

    def encode(self, texts, normalize_embeddings=True, convert_to_numpy=True):
        x = self.vec.transform(texts).toarray()
        return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-9)


@pytest.fixture
def fake(monkeypatch, tmp_path):
    E._model.cache_clear(); E._examples.cache_clear()
    monkeypatch.setattr(E, "_model", lambda: FakeEncoder())
    monkeypatch.setattr(E, "CACHE_DIR", tmp_path)
    yield
    E._examples.cache_clear()


def test_examples_cover_all_12_intents_with_8_plus_each():
    import yaml
    from f1rag.contracts import INTENTS
    data = yaml.safe_load((E.HERE / "examples.yaml").read_text(encoding="utf-8"))
    assert set(data) == set(INTENTS) and all(len(v) >= 8 for v in data.values())


def test_masking_hides_names_and_years():
    assert E.mask("Who won the 2019 German Grand Prix?") == "who won the year race"
    assert E.mask("How many wins did Hamilton have at Silverstone before 2020?") == \
        "how many wins did driver have at circuit before year"
    assert E.mask("How reliable was Williams between 2014 and 2021?") == \
        "how reliable was team between year and year"


def test_examples_are_embedded_once_and_cached(fake, tmp_path):
    E.similarities("Who won the 2019 German Grand Prix?")
    assert len(list(tmp_path.glob("examples_*.npy"))) == 1


def test_high_tau_forces_rephrase(fake):
    r = E.classify_embedding("Who won the 2019 German Grand Prix?", tau=1.01, delta=0.0)   # cosine <= 1
    assert r.needs_rephrase and "tau" in r.reason


def test_large_margin_forces_rephrase(fake):
    r = E.classify_embedding("Who won the 2019 German Grand Prix?", tau=0.0, delta=0.99)
    assert r.needs_rephrase and "margin" in r.reason


def test_oos_by_rule_even_when_a_circuit_is_named(fake):
    r = E.classify_embedding("What's the weather in Monza tomorrow?", tau=0.0, delta=0.0)
    assert r.label == "out_of_scope" and "rule" in r.reason


def test_oos_never_by_similarity_alone(fake, monkeypatch):
    # force the OOS examples to be the nearest for an F1 question -> must ask, not refuse
    monkeypatch.setattr(E, "similarities", lambda msg, mentions=None: (
        {"out_of_scope": 0.9, "race_result": 0.5, "pit_stops": 0.1},
        {"out_of_scope": "x", "race_result": "y", "pit_stops": "z"}))
    r = E.classify_embedding("Who won the 2019 German Grand Prix?", tau=0.0, delta=0.0)
    assert r.needs_rephrase and r.label is None


def test_tuning_writes_config(fake, monkeypatch, tmp_path):
    monkeypatch.setattr(E, "CONFIG", tmp_path / "cfg.json")
    out = E.tune_thresholds([("Who won the 2019 German Grand Prix?", "race_result"),
                             ("Tell me a joke", "out_of_scope")],
                            taus=[0.0, 0.3], deltas=[0.0, 0.05])
    assert {"tau", "delta", "dev_correct"} <= set(out) and (tmp_path / "cfg.json").exists()


def _real_model_available():
    try:
        E._model.cache_clear(); E._model(); return True
    except Exception:
        return False


@pytest.mark.skipif(not _real_model_available(), reason="real embedding model not downloadable here")
def test_real_model_brief_examples():
    E._examples.cache_clear()
    for q, lab in [("Who won the 2019 German Grand Prix?", "race_result"),
                   ("What was the fastest pit stop at the 2023 Qatar Grand Prix?", "pit_stops"),
                   ("Which drivers changed teams between 2020 and 2021?", "season_history")]:
        assert E.classify_embedding(q, tau=0.0, delta=0.0).label == lab
