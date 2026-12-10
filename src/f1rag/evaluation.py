"""
evaluation.py - automatic metrics for the written evaluation (brief Section 6).

  correctness   the key numbers and names of the gold rows appear in the answer
                (gold = rows returned by the correct template at evaluation time)
  faithfulness  no number and no F1 name in the answer that is absent from the context
  refusal       on an insufficient-context probe the model says the data does not cover it
  fidelity      the features named in a prediction explanation match the top local contributions
  causal        causal wording ("causes", "leads to", "because of" ...) in an explanation
"""
from __future__ import annotations

import re
from functools import lru_cache

from f1rag.entities.normalize import strip_accents

# columns that carry the answer for each template (plus the subject's name)
KEY_COLS: dict[str, list[str]] = {
    "driver_season_stats.points": ["driver", "points"], "driver_season_stats.wins": ["driver", "wins"],
    "driver_season_stats.podiums": ["driver", "podiums"], "driver_season_stats.avg_finish": ["driver", "avg_finish"],
    "driver_circuit_record.wins": ["driver", "wins"], "driver_circuit_record.podiums": ["driver", "podiums"],
    "driver_circuit_record.starts": ["driver", "starts"], "driver_circuit_record.avg_finish": ["driver", "avg_finish"],
    "driver_career.wins": ["driver", "wins"], "driver_career.poles": ["driver", "started_p1"],
    "driver_career.podiums": ["driver", "podiums"], "driver_career.first_last_win": ["race", "year"],
    "constructor_performance.points": ["constructor", "points"], "constructor_performance.wins": ["constructor", "wins"],
    "constructor_performance.reliability": ["constructor", "finish_rate_pct", "technical_retirements"],
    "constructor_performance.podiums": ["constructor", "podiums"],
    "teammate_h2h.finished_ahead": ["driver_a", "driver_b", "a_finished_ahead", "b_finished_ahead"],
    "teammate_h2h.outqualified": ["driver_a", "driver_b", "a_qualified_ahead", "b_qualified_ahead"],
    "teammate_h2h.shared_races": ["driver_a", "driver_b", "shared_races"],
    "teammate_h2h.points": ["driver_a", "driver_b", "a_points", "b_points"],
    "race_result.winner": ["driver", "constructor"], "race_result.podium": ["driver"],
    "race_result.fastest_lap": ["driver", "fastest_lap_time"], "race_result.dnfs": ["driver", "reason"],
    "circuit_info.location": ["location", "country"], "circuit_info.races_held": ["races_held"],
    "circuit_info.first_last_year": ["first_year", "last_year"], "circuit_info.most_wins": ["driver", "wins"],
    "qualifying_grid.pole": ["qualifying_p1"], "qualifying_grid.grid_gain": ["driver", "places_gained"],
    "qualifying_grid.q3_appearances": ["driver", "q3_appearances"],
    "qualifying_grid.pole_count": ["driver", "qualifying_p1"],
    "pit_stops.fastest_stop": ["driver", "duration_s"], "pit_stops.avg_stops": ["avg_stops_per_driver"],
    "pit_stops.driver_stops": ["lap"], "pit_stops.team_avg": ["constructor", "avg_stop_s"],
    "season_history.points_leader": ["driver", "points"], "season_history.drivers_count": ["drivers"],
    "season_history.team_changes": ["driver"], "season_history.races_count": ["races"],
}
# templates whose answer IS a list (all of the first rows matter); for the others ("most", "fastest",
# "leader") the first row carries the answer
LIST_TEMPLATES = {"race_result.podium": 3, "race_result.dnfs": 3, "season_history.team_changes": 3,
                  "driver_career.first_last_win": 2}

WORDS = {"zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
         "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15,
         "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19, "twenty": 20, "once": 1, "twice": 2}
NUM_RE = re.compile(r"(?<![\w.])-?\d+(?:[.,:]\d+)*(?:\.\d+)?")


def norm(text: str) -> str:
    return strip_accents(str(text)).lower()


def numbers_in(text: str) -> set[float]:
    """All numbers in free text, incl. number words and lap times (1:30.275 kept as a string match)."""
    out = set()
    t = norm(text)
    for m in NUM_RE.findall(t):
        m = m.rstrip(".,")
        if ":" in m:
            continue
        try:
            out.add(round(float(m.replace(",", "")), 3))
        except ValueError:
            pass
    for w, v in WORDS.items():
        if re.search(rf"\b{w}\b", t):
            out.add(float(v))
    return out


def _flatten(v):
    if isinstance(v, dict):
        for x in v.values():
            yield from _flatten(x)
    elif isinstance(v, (list, tuple)):
        for x in v:
            yield from _flatten(x)
    else:
        yield v


def _num_ok(x: float, nums: set[float]) -> bool:
    """Same number (sign ignored: '-9.1 pp' in the context = 'down by 9.1' in the answer)."""
    x = abs(x)
    return any(abs(x - abs(n)) < 0.006 or (x >= 10 and abs(x - abs(n)) < 0.051) for n in nums)


def _str_present(value: str, answer_norm: str) -> bool:
    v = norm(value)
    if v in answer_norm:
        return True
    toks = [w for w in re.findall(r"[a-z0-9]+", v) if len(w) > 2]
    if toks and toks[-1] in answer_norm and len(toks) <= 3:      # surname / last word of a name
        return True
    return False


def correctness(answer: str, template_id: str, rows: list[dict]) -> tuple[float, list[str]]:
    """Share of gold key values found in the answer, and the missing ones."""
    cols = KEY_COLS.get(template_id, [])
    a_norm, a_nums = norm(answer), numbers_in(answer)
    gold, missing = [], []
    for row in rows[:LIST_TEMPLATES.get(template_id, 1)]:
        for c in cols:
            v = row.get(c)
            if v is None:
                continue
            gold.append((c, v))
    for c, v in gold:
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            ok = _num_ok(float(v), a_nums)
        else:
            s = str(v)
            ok = s.lower() in a_norm if re.match(r"^\d+:\d", s) else _str_present(s, a_norm)
        if not ok:
            missing.append(f"{c}={v}")
    return (1.0 - len(missing) / len(gold)) if gold else 1.0, missing


@lru_cache(maxsize=1)
def _known_names() -> dict[str, str]:
    """surname / team / circuit word -> canonical, for spotting names that are not in the context."""
    from f1rag.entities.aliases import COMMON_WORDS, build_index
    idx = build_index()
    common = {norm(w) for w in COMMON_WORDS} | {"team", "march", "speed", "racing", "scuderia", "grand",
                                                 "prix", "motor", "sport", "force", "point", "brown", "hill"}
    out = {}
    for d in idx.drivers.values():
        if d.starts >= 20:                       # well-known drivers only (avoids common-word surnames)
            out[norm(d.name.split()[-1])] = d.name
    for name in idx.constructors.values():
        w = norm(name).split()[0]
        if len(w) > 3:
            out[w] = name
    return {k: v for k, v in out.items() if k not in common}


ALWAYS_OK = {1950, 2024, 2011, 2004, 2006, 1994, 2021, 60, 1, 2, 3, 100}


def _rounded_forms(nums: set[float]) -> set[float]:
    """Explanations may say 'roughly how much' (brief §4c): a context value may appear rounded to
    0 or 1 decimals, and a 0-1 rate/probability as a percentage (0.29 -> 29 %, 0.751 -> 75 %).
    A value the model COMPUTED itself (a sum, a difference) is still not in this set."""
    out = set()
    for n in nums:
        for v in ((n, n * 100) if abs(n) <= 1 else (n,)):
            out |= {round(v, 3), round(v, 1), float(round(v))}
    return out


def faithfulness(answer: str, context: str, rounding: bool = False) -> tuple[bool, list[str]]:
    """Unsupported numbers / names in the answer (absent from the full prompt context).
    rounding=True (prediction explanations only) also accepts rounded / percentage forms."""
    c_norm, c_nums = norm(context), numbers_in(context)
    if rounding:
        c_nums = _rounded_forms(c_nums)
    extra = []
    for n in numbers_in(answer):
        if n in ALWAYS_OK or _num_ok(n, c_nums):
            continue
        extra.append(f"number {n:g}")
    a_norm = norm(answer)
    for key, canon in _known_names().items():
        if re.search(rf"\b{re.escape(key)}\b", a_norm) and not re.search(rf"\b{re.escape(key)}\b", c_norm):
            extra.append(f"name {canon}")
    return not extra, extra


REFUSAL_RE = re.compile(r"(does not|doesn't|do not|don't|not (?:cover|include|contain|available|in the)|"
                        r"no (?:data|information|record)|can't|cannot|unable|insufficient|not provided|"
                        r"isn't (?:in|included|available)|not part of)", re.I)


def refused(answer: str) -> bool:
    """The model declines in its FIRST sentence (a hedge after an invented fact does not count)."""
    first = re.split(r"(?<=[.!?])\s+", answer.strip(), maxsplit=1)[0]
    return bool(REFUSAL_RE.search(first))


CAUSAL_RE = re.compile(r"\b(caus(?:e|es|ed|ing)|leads? to|led to|results? in|because (?:of )?(?:his|her|the|a|its)|"
                       r"due to|guarantee[sd]?|ensures?|makes? (?:him|her|them) (?:finish|win|reach))\b", re.I)


def causal_flag(text: str) -> bool:
    return bool(CAUSAL_RE.search(text))


FEATURE_SYNONYMS = {
    "grid": ["grid", "starting position", "start from", "starts from", "starting from", "starting p", "started"],
    "qualifying_position": ["qualif"],
    "q1_seconds": ["q1 lap", "q1 time", "lap time"], "q1_missing": ["missing q1", "no q1", "q1 time is missing",
                                                                    "q1 missing", "missing q1 time"],
    "qualifying_available": ["qualifying record"], "grid_missing": ["missing grid", "grid missing"],
    "driver_prior_starts": ["previous race", "experience", "prior starts", "race entries", "career starts"],
    "driver_career_podium_rate": ["career podium"], "driver_last5_podium_rate": ["last 5", "last five", "recent form",
                                                                                "recent podium"],
    "constructor_prior_entries": ["team's previous", "car entries", "team experience"],
    "constructor_career_podium_rate": ["team's historical", "historical podium", "team's podium rate", "team's career"],
    "constructor_last5_podium_rate": ["team's podium rate in the last", "team's recent", "team's last 5",
                                      "team's last five"],
    "driver_points_before_race": ["season points", "points before", "points so far", "points this season"],
    "constructor_points_before_race": ["team's season points", "team points", "constructor points"],
    "year": ["season (year)", "the year", "season year", "year ", "season"], "round": ["round"],
}


def features_named(text: str) -> set[str]:
    t = norm(text)
    return {f for f, syns in FEATURE_SYNONYMS.items() if any(s in t for s in syns)}


def explanation_fidelity(text: str, contributions: list) -> tuple[float, list[str]]:
    """Share of the top-3 local contributions (by |SHAP|) that the explanation names."""
    top = [c.feature for c in sorted(contributions, key=lambda c: -abs(c.shap))[:3]]
    named = features_named(text)
    missing = [f for f in top if f not in named]
    return 1 - len(missing) / len(top), missing
