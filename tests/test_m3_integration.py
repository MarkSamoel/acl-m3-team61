"""Milestone 3 integration checks that need no database, no network and no LLM."""
import re

import pytest

from f1rag.contracts import DriverRef, Entities, FEATURE_COLUMNS, RaceRef
from f1rag.evaluation import causal_flag, correctness, faithfulness, refused
from f1rag.llm.prompts import answer_messages, render
from f1rag.pipeline import merge, update_cache
from f1rag.prediction.features import feature_specs, modelling_table, validate
from f1rag.retrieval.templates import FACTS, T

NORRIS, LECLERC = DriverRef(846, "Lando Norris"), DriverRef(844, "Charles Leclerc")


# ------------------------------------------------------------------ templates
def test_forty_templates_cover_every_question_type_metric():
    from f1rag.intents.labels import METRICS, QUESTION_TYPES
    assert {(i, m) for i in QUESTION_TYPES for m in METRICS[i]} == set(T)


@pytest.mark.parametrize("key", list(T) + list(FACTS))
def test_templates_are_parameterised_and_bounded(key):
    t = T.get(key) or FACTS[key]
    q = t.cypher.strip()
    assert "{" not in q.replace("{driverId: $driverId}", "").split("RETURN")[-1] or "$" in q
    assert not re.search(r"\{(agg|cols|where|tail)\}", q), "unfilled fragment"
    last = q.splitlines()[-1]
    assert re.search(r"LIMIT \d+$", last) or re.search(r"(count|sum|avg|collect|min|max|size)\(",
                                                        q.split("RETURN")[-1]), "needs LIMIT or aggregation"
    assert "$" in q, "uses query parameters"


def test_templates_respect_m2_relationship_directions():
    allowed = {"FOR_RACE", "BY_DRIVER", "FOR_CONSTRUCTOR", "HAS_STATUS", "AT_CIRCUIT", "IN_SEASON"}
    for t in list(T.values()) + list(FACTS.values()):
        for rel in re.findall(r":([A-Z_]+)\]", t.cypher):
            assert rel in allowed


# ------------------------------------------------------------------ session cache
def test_followup_replaces_only_named_slot():
    cache = Entities(drivers=[LECLERC], season=2022)
    m = merge(cache, Entities(season=2020), True, "driver_season_stats", "podiums")
    assert m.drivers == [LECLERC] and m.season == 2020
    m = merge(m, Entities(drivers=[NORRIS]), True, "driver_season_stats", "podiums")
    assert m.drivers == [NORRIS] and m.season == 2020


def test_new_question_does_not_inherit_optional_time_filters():
    cache = Entities(drivers=[NORRIS], season=2019)
    m = merge(cache, Entities(), False, "driver_career", "wins")      # "How many career wins does he have?"
    assert m.drivers == [NORRIS] and m.season is None


def test_new_question_does_not_guess_missing_season():
    cache = Entities(season=2019, race=RaceRef(1, "German Grand Prix", 2019, "2019-07-28"))
    m = merge(cache, Entities(), False, "constructor_performance", "wins")
    assert m.season is None                                          # -> check_required asks


def test_new_season_invalidates_cached_race():
    cache = Entities(race=RaceRef(1, "German Grand Prix", 2019, "2019-07-28"), season=2019)
    assert update_cache(cache, Entities(season=2021)).race is None


# ------------------------------------------------------------------ features / manual input
def test_feature_table_reproduces_m1_split_sizes():
    mt = modelling_table()
    assert len(mt) == 26668
    assert [len(mt[mt.year.between(a, b)]) for a, b in ((2006, 2019), (2020, 2021), (2022, 2024))] == [5775, 780, 1359]


def test_manual_input_validation_refuses_missing_and_out_of_range():
    ok = {"grid": 3, "driver_prior_starts": 50, "constructor_prior_entries": 500, "driver_points_before_race": 10,
          "constructor_points_before_race": 20, "year": 2021, "round": 5}
    assert validate(ok) == []
    assert any("Round" in e for e in validate({**ok, "round": 40}))
    assert any("Starting grid" in e and "required" in e for e in validate({**ok, "grid": None}))
    assert set(feature_specs()) == set(FEATURE_COLUMNS)


# ------------------------------------------------------------------ prompt + metrics
def test_prompt_has_persona_context_task_and_hides_ids():
    from f1rag.contracts import Retrieval
    r = Retrieval("x.y", "MATCH ...", {}, ["driver", "wins", "driverId"],
                  [{"driver": "Lando Norris", "wins": 4, "driverId": 846}], False, False, scope_note="scope")
    p = render(answer_messages("q?", "driver_career", "wins", Entities(drivers=[NORRIS]), r, few_shot=False))
    assert "[SYSTEM]" in p and "### Context" in p and "### Task" in p
    assert "driverId" not in p.split("### Context")[1]


def test_metrics():
    rows = [{"driver": "Lewis Hamilton", "circuit": "Silverstone Circuit", "starts": 13, "wins": 6}]
    assert correctness("Lewis Hamilton won six times at Silverstone.", "driver_circuit_record.wins", rows)[0] == 1
    assert correctness("Hamilton won 5 times.", "driver_circuit_record.wins", rows)[0] < 1
    assert faithfulness("Hamilton won 6 of 13 starts.", "Lewis Hamilton wins 6 starts 13")[0]
    assert not faithfulness("Hamilton won 6 of 14 starts.", "Lewis Hamilton wins 6 starts 13")[0]
    assert refused("The knowledge graph does not cover salaries. Norris scored 184 points.")
    assert not refused("Norris earned $184. The data does not cover more.")
    assert causal_flag("He finished third due to his grid slot") and not causal_flag("The model relies on grid")


# ------------------------------------------------------------------ race named only by year
@pytest.mark.parametrize("q,metric", [("who won the 2019 grand prix", "winner"), ("Who won the race in 2019?", "winner"),
                                      ("podium of the 2021 race", "podium")])
def test_result_question_without_race_routes_to_race_result(q, metric):
    from f1rag.understand import classify_intent
    d = classify_intent(q)
    assert d.intent.label == "race_result" and d.metric == metric


def test_non_f1_winner_question_is_not_a_race_question():
    from f1rag.understand import classify_intent
    assert classify_intent("Who won the 2022 FIFA World Cup?").intent.label != "race_result"


def test_other_sports_are_out_of_scope():
    from f1rag.understand import classify_intent
    assert classify_intent("Who won the 2022 FIFA World Cup?").intent.label == "out_of_scope"
