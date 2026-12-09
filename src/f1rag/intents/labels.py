"""
labels.py - intent labels, metrics and required slots (Member 1 <-> Member 2 agreement).

STATUS: proposed by Amr on 4 Dec. Mark (Member 2) must confirm the metric strings,
because his template registry keys are (intent, metric). Change both sides together.
"""
from f1rag.contracts import INTENTS

# 4 different questions per question-type intent = 4 metrics (brief: "4 different questions,
# not 4 paraphrases"). The first metric is the default when the message names none.
METRICS: dict[str, list[str]] = {
    "driver_season_stats":     ["points", "wins", "podiums", "avg_finish"],
    "driver_circuit_record":   ["wins", "podiums", "starts", "avg_finish"],
    "driver_career":           ["wins", "poles", "podiums", "first_last_win"],   # first_last_win: first AND most recent win
    "constructor_performance": ["points", "wins", "reliability", "podiums"],
    "teammate_h2h":            ["finished_ahead", "outqualified", "shared_races", "points"],
    "race_result":             ["winner", "podium", "fastest_lap", "dnfs"],
    "circuit_info":            ["location", "races_held", "first_last_year", "most_wins"],
    "qualifying_grid":         ["pole", "grid_gain", "q3_appearances", "pole_count"],
    "pit_stops":               ["fastest_stop", "avg_stops", "driver_stops", "team_avg"],
    "season_history":          ["points_leader", "drivers_count", "team_changes", "races_count"],
    "podium_prediction":       [],
    "out_of_scope":            [],
}

# Slots that must be filled before a template can run. A tuple inside the list means
# "any one of these is enough". Missing -> Clarification (Phase 4), never a guess.
REQUIRED_SLOTS: dict[tuple[str, str], list] = {
    **{("driver_season_stats", m): ["driver", "season"] for m in METRICS["driver_season_stats"]},
    **{("driver_circuit_record", m): ["driver", "circuit"] for m in METRICS["driver_circuit_record"]},
    **{("driver_career", m): ["driver"] for m in METRICS["driver_career"]},
    **{("constructor_performance", m): ["constructor", ("season", "year_range")]
       for m in METRICS["constructor_performance"]},
    **{("teammate_h2h", m): ["driver2"] for m in METRICS["teammate_h2h"]},
    **{("race_result", m): ["race"] for m in METRICS["race_result"]},
    **{("circuit_info", m): ["circuit"] for m in METRICS["circuit_info"]},
    ("qualifying_grid", "pole"): ["race"],
    ("qualifying_grid", "grid_gain"): ["race"],
    ("qualifying_grid", "q3_appearances"): ["driver", "season"],
    ("qualifying_grid", "pole_count"): ["driver", "season"],
    ("pit_stops", "fastest_stop"): ["race"],
    ("pit_stops", "avg_stops"): ["race"],
    ("pit_stops", "driver_stops"): ["driver", "race"],
    ("pit_stops", "team_avg"): ["race"],
    ("season_history", "points_leader"): ["season"],
    ("season_history", "drivers_count"): ["season"],
    ("season_history", "team_changes"): ["year_range"],
    ("season_history", "races_count"): ["season"],
    ("podium_prediction", ""): ["driver", "race"],
}

QUESTION_TYPES = [i for i in INTENTS if i not in ("podium_prediction", "out_of_scope")]

assert set(METRICS) == set(INTENTS), "METRICS must cover all 12 intents"
assert len(QUESTION_TYPES) == 10
assert all(len(METRICS[i]) == 4 for i in QUESTION_TYPES), "4 metrics per question type"
