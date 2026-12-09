"""Phase 4 checks: follow-ups, ambiguity, typos, missing slots, OOS keeps the cache.

`Conversation` is a SMALL STAND-IN for Karim's session cache (Member 4), used only to test
Member 1 end to end: it replaces only the slots the new message names (brief §1.b)."""
import copy

import pytest

from f1rag.contracts import Entities
from f1rag.entities.resolver import answer_clarification
from f1rag.understand import check_required, classify_intent, extract_entities

HAMILTON, NORRIS, LECLERC, MICK, MICHAEL, RALF, MAX, JOS = 1, 846, 844, 854, 30, 23, 830, 50
NICO_ROSBERG = 3


class Conversation:
    def __init__(self):
        self.intent = self.metric = None
        self.ent = Entities()

    def ask(self, msg):
        d = classify_intent(msg, self.intent, self.metric)
        res = extract_entities(msg, context=self.ent, followup=d.intent.is_followup)
        out = {"intent": d.intent.label, "metric": d.metric, "followup": d.intent.is_followup,
               "rephrase": d.intent.needs_rephrase, "clarify": res.clarification,
               "notes": res.notes}
        if d.intent.label == "out_of_scope" or d.intent.needs_rephrase or res.clarification:
            return out                                 # cache untouched (brief: OOS keeps it)
        new = res.entities
        merged = copy.deepcopy(self.ent)
        if new.drivers:
            merged.drivers = new.drivers
        for slot in ("constructor", "circuit", "race", "season", "before_year", "grid",
                     "qualifying_position"):
            if getattr(new, slot) is not None:
                setattr(merged, slot, getattr(new, slot))
        if new.year_from or new.year_to:
            merged.year_from, merged.year_to, merged.season = new.year_from, new.year_to, None
        elif new.season is not None:
            merged.year_from = merged.year_to = None
        if new.race is None and (new.season is not None) and merged.race is not None:
            merged.race = None                           # new season invalidates the old race
        out["missing"] = check_required(d.intent.label, d.metric, merged)
        self.intent, self.metric, self.ent = d.intent.label, d.metric, merged
        out["entities"] = merged
        return out


# ---------------------------------------------------------------- the brief's follow-ups
def test_brief_followup_chain():
    c = Conversation()
    r = c.ask("How many podiums did Leclerc get in 2022?")
    assert r["intent"] == "driver_season_stats" and r["metric"] == "podiums"
    r = c.ask("And in 2020?")                                   # keeps driver, replaces season
    assert r["followup"] and r["intent"] == "driver_season_stats" and r["metric"] == "podiums"
    assert [d.driverId for d in r["entities"].drivers] == [LECLERC] and r["entities"].season == 2020
    r = c.ask("What about Norris?")                             # keeps season, replaces driver
    assert r["followup"] and [d.driverId for d in r["entities"].drivers] == [NORRIS]
    assert r["entities"].season == 2020
    r = c.ask("2021?")                                          # reuses the cached driver
    assert r["followup"] and r["entities"].season == 2021
    assert [d.driverId for d in r["entities"].drivers] == [NORRIS]
    r = c.ask("How many points did he score in 2019?")          # "he" = cached driver
    assert r["intent"] == "driver_season_stats" and r["metric"] == "points"
    assert [d.driverId for d in r["entities"].drivers] == [NORRIS] and r["entities"].season == 2019


def test_out_of_domain_does_not_clear_cache():
    c = Conversation()
    c.ask("How many wins did Hamilton have at Silverstone before 2020?")
    r = c.ask("What's the weather in Monza tomorrow?")
    assert r["intent"] == "out_of_scope"
    r = c.ask("What about Norris?")
    assert r["followup"] and r["intent"] == "driver_circuit_record"
    assert r["entities"].circuit.circuitId == 9 and r["entities"].before_year == 2020


def test_followup_without_cache_asks_to_rephrase():
    d = classify_intent("And in 2020?")
    assert d.intent.needs_rephrase and d.intent.label is None


def test_new_question_is_not_a_followup():
    c = Conversation()
    c.ask("How many podiums did Leclerc get in 2022?")
    r = c.ask("Who won the 2019 German Grand Prix?")
    assert not r["followup"] and r["intent"] == "race_result"


def test_followup_can_change_the_metric():
    c = Conversation()
    c.ask("How many podiums did Leclerc get in 2022?")
    r = c.ask("and wins?")
    assert r["followup"] and r["metric"] == "wins" and r["entities"].season == 2022


# ---------------------------------------------------------------- ambiguity
def test_schumacher_without_season_asks_with_all_three():
    res = extract_entities("How many wins did Schumacher get?")
    q = res.clarification
    assert q and q.slot == "driver" and {o.driverId for o in q.options} == {MICHAEL, RALF, MICK}
    assert "Michael Schumacher (1991-2012)" in q.question


def test_schumacher_with_season_is_resolved_and_explained():
    res = extract_entities("How did Schumacher do in 2021?")
    assert res.clarification is None and res.entities.drivers[0].driverId == MICK
    assert any("only Mick Schumacher raced in 2021" in n for n in res.notes)


def test_cached_season_disambiguates_a_followup():
    res = extract_entities("What about Verstappen?", context=Entities(season=1996), followup=True)
    assert res.entities.drivers[0].driverId == JOS


def test_hamilton_dominance_rule():
    res = extract_entities("How many career wins does Hamilton have?")
    assert res.clarification is None and res.entities.drivers[0].driverId == HAMILTON
    assert any("assumed Lewis Hamilton" in n and "Duncan Hamilton" in n for n in res.notes)


@pytest.mark.parametrize("q", ["Verstappen's career poles", "Rosberg career wins", "Senna wins"])
def test_no_dominant_candidate_asks(q):
    assert extract_entities(q).clarification.slot == "driver"


def test_rosberg_2016_is_nico():
    assert extract_entities("Rosberg points in 2016").entities.drivers[0].driverId == NICO_ROSBERG


def test_villeneuve_is_a_driver_not_the_circuit():
    q = extract_entities("How many wins did Villeneuve have?").clarification
    assert q and q.slot == "driver"                              # Gilles or Jacques -> ask


# ---------------------------------------------------------------- typos
def test_typo_accepted_with_note():
    res = extract_entities("How many wins did Hamiltn have in 2019?")
    assert res.entities.drivers[0].driverId == HAMILTON
    assert any("typo match" in n for n in res.notes)


def test_bigger_typo_asks():
    res = extract_entities("Wins for Hamiton?")          # one letter off -> accepted or asked
    assert res.clarification or res.entities.drivers[0].driverId == HAMILTON
    res = extract_entities("Podiums for Leklerk in 2022")       # not the 1960s driver de Klerk
    assert res.clarification.question == "Did you mean Charles Leclerc?"
    assert res.clarification.options == [LECLERC]


# ---------------------------------------------------------------- races and missing slots
def test_race_without_year_asks():
    q = extract_entities("Who won the German Grand Prix?").clarification
    assert q.slot == "race" and "Which year" in q.question


def test_race_that_did_not_happen_that_year():
    q = extract_entities("Who won the 2023 German Grand Prix?").clarification
    assert q.slot == "race" and "no German Grand Prix in 2023" in q.question


def test_missing_season_asks():
    e = extract_entities("How many podiums did Leclerc get?").entities
    q = check_required("driver_season_stats", "podiums", e)
    assert q and q.slot == "season"


def test_h2h_needs_two_drivers():
    e = extract_entities("How did Norris do against his teammate?").entities
    assert check_required("teammate_h2h", "finished_ahead", e).slot == "driver2"


def test_circuit_plus_season_becomes_the_race():
    e = extract_entities("Quickest stop in Qatar 2023").entities
    assert check_required("pit_stops", "fastest_stop", e) is None and e.race.raceId == 1115
    e = extract_entities("Who started first at Monza 2021?").entities
    assert check_required("qualifying_grid", "pole", e) is None and e.race.year == 2021


def test_team_changes_from_a_single_season():
    e = extract_entities("Which drivers changed teams in 2021?").entities
    assert check_required("season_history", "team_changes", e) is None
    assert (e.year_from, e.year_to) == (2020, 2021)


def test_prediction_needs_driver_and_race():
    e = extract_entities("Predict Norris at the 2024 Miami GP starting P3").entities
    assert check_required("podium_prediction", None, e) is None and e.grid == 3
    e = extract_entities("Predict Norris").entities
    assert check_required("podium_prediction", None, e).slot == "race"


def test_stale_season_does_not_resolve_a_new_question():
    c = Conversation()
    c.ask("How did Mick Schumacher do in 2021?")
    r = c.ask("How many wins did Schumacher get?")           # new question: must ask, not reuse 2021
    assert r["clarify"] is not None and r["clarify"].slot == "driver"


@pytest.mark.parametrize("reply,expected", [
    ("Michael", MICHAEL), ("mick schumacher", MICK), ("Ralf please", RALF),
    ("the first one", MICHAEL), ("the last", MICK), ("2", RALF), ("Micheal", MICHAEL),
])
def test_answer_to_which_schumacher(reply, expected):
    q = extract_entities("How many wins did Schumacher get?").clarification
    assert answer_clarification(reply, q).driverId == expected


def test_unclear_reply_asks_again():
    q = extract_entities("How many wins did Schumacher get?").clarification
    assert answer_clarification("Schumacher", q) is None        # still ambiguous
    assert answer_clarification("no idea", q) is None


def test_answer_to_which_year():
    q = extract_entities("Who won the German Grand Prix?").clarification
    assert answer_clarification("2019 please", q) == 2019


def test_other_question_about_a_driver_is_not_a_followup():
    c = Conversation()
    c.ask("when was the last time leclerc won race")
    r = c.ask("first name of leclerc")                # not a follow-up, and not a question type we have
    assert not r["followup"] and r["rephrase"]


def test_accidents_are_out_of_scope():
    assert classify_intent("last time hamilton made accident").intent.label == "out_of_scope"


def test_last_win_metric():
    d = classify_intent("when was the last time leclerc won race")
    assert d.intent.label == "driver_career" and d.metric == "first_last_win"


def test_full_question_while_clarification_pending_is_a_new_question():
    from f1rag.understand import reply_to_clarification
    q = extract_entities("the year that senna won the race").clarification
    assert reply_to_clarification("Ayrton", q).driverId == 102
    assert reply_to_clarification("Bruno", q).driverId != 102
    assert reply_to_clarification("when was the last time ayrton senna won race", q) is None
