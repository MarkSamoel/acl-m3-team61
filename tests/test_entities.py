"""Phase 0 + Phase 1 checks (run: pytest -q from the Member1_Intent_Entities folder)."""
import pytest

from f1rag.contracts import INTENTS
from f1rag.entities.extractor import extract_mentions, to_entities
from f1rag.intents.labels import METRICS, QUESTION_TYPES, REQUIRED_SLOTS

# IDs straight from the CSVs (= the KG): drivers
HAMILTON, DUNCAN_HAMILTON, LECLERC, NORRIS, RICCIARDO, PEREZ = 1, 708, 844, 846, 817, 815
RALF, MICHAEL, MICK, JOS, MAX = 23, 30, 854, 50, 830
DAMON_HILL, GRAHAM_HILL, PHIL_HILL = 71, 289, 403
# constructors / circuits / races
MCLAREN, WILLIAMS, FERRARI, RED_BULL, MERCEDES, LOTUS = 1, 3, 6, 9, 131, 205
SILVERSTONE, MONZA, SPA, INTERLAGOS, RBR, CATALUNYA = 9, 14, 13, 18, 70, 4
GERMAN_GP_2019, QATAR_GP_2023, MIAMI_GP_2024 = 1020, 1115, 1126


def ids(mentions):
    return [m.ids for m in mentions]


# ---------------------------------------------------------------- Phase 0
def test_twelve_intents_and_four_metrics_each():
    assert len(INTENTS) == 12
    assert len(QUESTION_TYPES) == 10
    assert all(len(METRICS[i]) == 4 for i in QUESTION_TYPES)
    assert all((i, m) in REQUIRED_SLOTS for i in QUESTION_TYPES for m in METRICS[i])


# ---------------------------------------------------------------- drivers
@pytest.mark.parametrize("text,expected", [
    ("Lewis Hamilton", [[HAMILTON]]),
    ("HAM", [[HAMILTON]]),
    ("Leclerc", [[LECLERC]]),
    ("Checo", [[PEREZ]]),
    ("Sergio Perez", [[PEREZ]]),          # accent-insensitive (Pérez)
    ("Max Verstappen", [[MAX]]),
])
def test_driver_resolves(text, expected):
    assert ids(extract_mentions(text).drivers) == expected


@pytest.mark.parametrize("text,candidates", [
    ("Schumacher", [RALF, MICHAEL, MICK]),      # brief's own example -> must ask
    ("MSC", [MICHAEL, MICK]),                   # Michael and Mick share the code
    ("Verstappen", [JOS, MAX]),
    ("Hamilton", [HAMILTON, DUNCAN_HAMILTON]),  # resolver (Phase 4) decides
    ("Hill won at Spa", [DAMON_HILL, GRAHAM_HILL, PHIL_HILL]),
])
def test_driver_ambiguity_is_kept_not_guessed(text, candidates):
    assert extract_mentions(text).drivers[0].ids == candidates


@pytest.mark.parametrize("text", ["ham sandwich", "uphill", "the driver with most wins",
                                  "max points in a season"])
def test_common_words_are_not_drivers(text):
    assert extract_mentions(text).drivers == []


# ---------------------------------------------------------------- constructors / circuits
@pytest.mark.parametrize("text,cid", [
    ("redbull", RED_BULL), ("Red Bull Racing", RED_BULL), ("mercedes amg", MERCEDES),
    ("Ferrari", FERRARI), ("McLaren", MCLAREN), ("Williams", WILLIAMS), ("Lotus", LOTUS),
])
def test_constructor_aliases(text, cid):
    assert ids(extract_mentions(text).constructors) == [[cid]]


@pytest.mark.parametrize("text,cid", [
    ("Monza", MONZA), ("Silverstone", SILVERSTONE), ("Spa", SPA), ("Interlagos", INTERLAGOS),
    ("São Paulo", INTERLAGOS), ("Barcelona", CATALUNYA), ("Red Bull Ring", RBR),
])
def test_circuit_aliases(text, cid):
    assert ids(extract_mentions(text).circuits) == [[cid]]


def test_longest_match_wins():
    m = extract_mentions("Red Bull at the Red Bull Ring")
    assert ids(m.constructors) == [[RED_BULL]] and ids(m.circuits) == [[RBR]]


# ---------------------------------------------------------------- races and years
@pytest.mark.parametrize("text,race", [
    ("Who won the 2019 German Grand Prix?", GERMAN_GP_2019),
    ("fastest pit stop at the 2023 Qatar Grand Prix", QATAR_GP_2023),
    ("Predict Norris at the 2024 Miami GP", MIAMI_GP_2024),
    ("German GP 2019", GERMAN_GP_2019),
    ("Germany GP in 2019", GERMAN_GP_2019),
])
def test_race_by_name_and_year(text, race):
    assert extract_mentions(text).races[0].raceIds == [race]


def test_race_without_year_lists_all_years():
    r = extract_mentions("Who won the German Grand Prix?").races[0]
    assert r.year is None and len(r.raceIds) > 50          # -> resolver asks "which year?"


@pytest.mark.parametrize("text,rng", [
    ("between 2014 and 2021", (2014, 2021)),
    ("2014-2021", (2014, 2021)),
    ("from 2020 to 2021", (2020, 2021)),
])
def test_year_ranges(text, rng):
    m = extract_mentions(text)
    assert (m.year_from, m.year_to) == rng and m.season is None


def test_before_and_season():
    m = extract_mentions("How many wins did Hamilton have at Silverstone before 2020?")
    assert m.before_year == 2020 and m.season is None
    assert extract_mentions("podiums for Leclerc in 2022").season == 2022


# ---------------------------------------------------------------- brief examples end to end
def test_brief_examples():
    m = extract_mentions("Who finished ahead more often, Norris or Ricciardo at McLaren?")
    assert ids(m.drivers) == [[NORRIS], [RICCIARDO]] and ids(m.constructors) == [[MCLAREN]]
    m = extract_mentions("How reliable was Williams between 2014 and 2021?")
    assert ids(m.constructors) == [[WILLIAMS]] and (m.year_from, m.year_to) == (2014, 2021)
    m = extract_mentions("Which driver gained the most places from the grid at Monza in 2021?")
    assert m.drivers == [] and ids(m.circuits) == [[MONZA]] and m.season == 2021


# ---------------------------------------------------------------- follow-up raw material
def test_followup_signals():
    assert extract_mentions("And in 2020?").named_slots == {"season"}
    assert extract_mentions("What about Norris?").named_slots == {"driver"}
    m = extract_mentions("How many points did he score in 2019?")
    assert m.pronoun_driver and m.season == 2019 and not m.drivers
    assert not extract_mentions("2021?").has_f1_entity


# ---------------------------------------------------------------- prediction inputs
def test_prediction_inputs():
    m = extract_mentions("Predict Norris at the 2024 Miami GP starting P3")
    assert m.grid == 3 and ids(m.drivers) == [[NORRIS]]
    assert extract_mentions("Leclerc qualified 2nd at Monaco 2024").qualifying_position == 2
    assert extract_mentions("Verstappen starting from pole in Bahrain").grid == 1


# ---------------------------------------------------------------- to_entities
def test_to_entities_fills_only_unambiguous_slots():
    ent, amb = to_entities(extract_mentions("Schumacher at Monza in 2021"))
    assert ent.drivers == [] and amb == {"driver": [RALF, MICHAEL, MICK]}
    assert ent.circuit.circuitId == MONZA and ent.season == 2021
    ent, amb = to_entities(extract_mentions("Who won the 2019 German Grand Prix?"))
    assert amb == {} and ent.race.raceId == GERMAN_GP_2019 and ent.race.date == "2019-07-28"
