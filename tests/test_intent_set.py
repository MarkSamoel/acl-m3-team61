"""Phase 5 guards on the labelled TEST set (brief: >= 50 questions, >= 4 per intent incl. OOS,
phrased differently from the examples used to build the classifiers)."""
import csv
from collections import Counter
from pathlib import Path

import yaml

from f1rag.contracts import INTENTS

ROOT = Path(__file__).resolve().parents[1]


def rows():
    out = list(csv.DictReader(open(ROOT / "eval" / "intent_set.csv", encoding="utf-8")))
    extra = ROOT / "eval" / "intent_set_teammates.csv"
    if extra.exists():
        out += [r for r in csv.DictReader(open(extra, encoding="utf-8")) if r["question"].strip()]
    return out


def test_size_and_coverage():
    rs = rows()
    assert len(rs) >= 50
    counts = Counter(r["label"] for r in rs)
    assert set(counts) == set(INTENTS) and min(counts.values()) >= 4
    assert any(r["history"].strip() for r in rs)               # follow-ups included


def test_labels_and_ids_valid():
    rs = rows()
    assert all(r["label"] in INTENTS for r in rs)
    assert len({r["id"] for r in rs}) == len(rs)


def test_not_copied_from_training_or_dev_phrasings():
    def norm(s):
        return " ".join(s.lower().replace("?", "").split())
    examples = {norm(p) for ps in yaml.safe_load(
        open(ROOT / "src" / "f1rag" / "intents" / "examples.yaml", encoding="utf-8")).values() for p in ps}
    dev = {norm(r["question"]) for r in csv.DictReader(open(ROOT / "eval" / "dev_questions.csv", encoding="utf-8"))}
    assert not [r["question"] for r in rows() if norm(r["question"]) in examples | dev]
