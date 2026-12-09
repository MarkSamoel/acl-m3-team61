"""Phase 2 checks: rule-based classifier on the dev and stress questions (eval/dev_questions.csv).
These are DEVELOPMENT questions (the rules were tuned on them). The honest score comes from
eval/intent_set.csv in Phase 5, which is phrased differently and partly written by teammates."""
import csv
from pathlib import Path

import pytest

from f1rag.entities.extractor import extract_mentions
from f1rag.intents.rules import classify_rules

ROWS = list(csv.DictReader(open(Path(__file__).parents[1] / "eval" / "dev_questions.csv", encoding="utf-8")))


@pytest.mark.parametrize("row", ROWS, ids=[r["question"][:40] for r in ROWS])
def test_dev_and_stress(row):
    r = classify_rules(row["question"])
    if row["label"] == "REPHRASE":
        assert r.needs_rephrase
        return
    assert not r.needs_rephrase and r.label == row["label"], (r.scores, r.evidence)
    if row["metric"]:
        assert r.metric == row["metric"]


def test_every_decision_is_explained():
    r = classify_rules("How many wins did Hamilton have at Silverstone before 2020?")
    assert r.label == "driver_circuit_record" and r.metric == "wins"
    assert any("driver + circuit" in e for e in r.evidence["driver_circuit_record"])
    ir = r.to_intent_result()
    assert ir.method == "rules" and 0 <= ir.second_score < ir.score < 1


def test_context_decides_driver_vs_team():
    assert extract_mentions("Victories for Prost across his whole career").drivers
    assert extract_mentions("How reliable was the Prost team in 1999?").constructors


def test_ordinal_words():
    assert extract_mentions("if he starts third at Monaco 2024").grid == 3
    assert extract_mentions("Norris qualified fifth in Miami 2024").qualifying_position == 5


def test_out_of_scope_needs_rule_evidence():
    assert classify_rules("What's the weather in Monza tomorrow?").label == "out_of_scope"   # names a circuit!
    assert classify_rules("Who will win the 2026 championship?").label == "out_of_scope"     # future season
    assert classify_rules("And in 2020?").needs_rephrase                                     # follow-up: Phase 4
