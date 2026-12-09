"""
rules.py - Phase 2: rule-based intent classifier (brief §1.a, approach 1).

How it decides:
  1. Each intent collects points from keyword/paraphrase patterns AND from the *shape* of the
     entities Phase 1 found (two drivers -> head-to-head, a race + "won" -> race result, ...).
  2. The highest total wins; the metric is then picked from that intent's metric patterns.
  3. No rule fired, or the top two are too close -> needs_rephrase (never guess).
Everything is visible in `RuleResult.evidence`, so the TA can see exactly why a label fired.
"""
from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass, field

from f1rag.contracts import IntentResult
from f1rag.entities.extractor import Mentions, extract_mentions
from f1rag.entities.normalize import strip_accents

from .labels import METRICS

MIN_SCORE = 3.0      # below this, no intent is convincing -> rephrase
MIN_MARGIN = 1.0     # best - second below this -> rephrase
LAST_SEASON = 2024   # the dataset ends with the 2024 season


def rx(pattern: str) -> re.Pattern:
    return re.compile(pattern)


# ---------------------------------------------------------------------------- vocabularies
W = {
    "predict": rx(r"\b(predict\w*|probability|chances?|odds|likely|likelihood|forecast|"
                  r"will\b.*\b(podium|finish|make|get|be)\b|can\b.*\bpodium|expected to|"
                  r"if (he|she|they) (starts?|qualif\w*))"),
    "pit": rx(r"\b(pit ?stops?|pit|stops?|pitstops?|pit crew|tyre change|tire change)\b"),
    "quali": rx(r"\b(poles?|pole position|pole sitter|polesitter|q3|q2|qualif\w*|"
                r"grid|places? gained|gained|positions? gained|climbed|from the back|front row|"
                r"start(ed|ing)? (first|from|on|at the front|p\d+))\b"),
    "h2h": rx(r"\b(teammates?|team ?mates?|head to head|h2h|versus|vs\.?|compared? to|"
              r"against|beat|out-?qualif\w*|ahead|more often|better than)\b"),
    "result": rx(r"\b(who won|won the|winner|podium|top (3|three)|fastest lap|dnfs?|"
                 r"retire\w*|did not finish|results?|finished (first|second|third)|classified|"
                 r"classification|standings? of the race)\b"),
    "circuit_q": rx(r"\b(where is|located|location|(which|what) (city|country)|country|city|"
                    r"tell me about|info\w*|details|about the (circuit|track)|circuit|track|races? held|"
                    r"hosted|host|held|how many (races|grands? prix|times)|first (race|held|grand prix)|"
                    r"last (race|held|grand prix)|when was|most (wins|successful|victories)|"
                    r"won the most( races)?)\b"),   # M3 integration fix: "Which driver has won the most at Monza?"
    "career": rx(r"\b(career|all[- ]time|in total|total|ever|first (win|victory)|maiden|"
                 r"last (win|victory|time)|latest (win|victory)|most recent (win|victory)|"
                 r"in his life|overall|so far)\b"),
    "driver_metric": rx(r"\b(points?|scored?|wins?|won|victor(y|ies)|podiums?|average|avg|"
                        r"mean|typically finish|finish(ed|ing)? position|starts?|raced|race(s)? at)\b"),
    "team_metric": rx(r"\b(points?|scored?|wins?|won|victor(y|ies)|podiums?|reliab\w*|dnf|"
                      r"retire\w*|finish rate|mechanical|how often\b.*\bfinish)\b"),
    "team_word": rx(r"\b(team|constructor|constructors|manufacturer)\b"),
    "season_q": rx(r"\b(champion\w*|title|points leader|led the (championship|standings)|"
                   r"topped|top of the (table|standings)|standings|won the (drivers|world)|"
                   r"most points|how many drivers|number of drivers|drivers (raced|competed|took part)|"
                   r"changed teams|switched teams|team changes|moved teams|changed team|switched|"
                   r"how many races|number of races|calendar|rounds)\b"),
    "f1": rx(r"\b(f1|formula|race|races|racing|driver|drivers|team|teams|constructor|grand prix|gp|"
             r"pole|podium|lap|pit|qualif\w*|champion\w*|season|circuit|track|win|wins|won|points|"
             r"grid|f1's)\b"),
    "non_f1": rx(r"\b(weather|rain|raining|temperature|forecast for|football|soccer|basketball|nba|"
                 r"tennis|cricket|world cup|fifa|olympics?|super bowl|premier league|champions league|golf|"
                 r"movie|film|song|music|recipe|cook|cooking|stock|share price|"
                 r"bitcoin|crypto|salary|salaries|earn|earns|net worth|paid|girlfriend|wife|married|"
                 r"how old|age|birthday|height|tall|lap ?times?|sprint|tyres?|tires?|engine|"
                 r"horsepower|top speed|crash\w*|accidents?|collisions?|penalt\w*|budget|sponsors?|tickets?|tv|"
                 r"capital of|president|translate|joke|poem)\b"),
}

METRIC_PATTERNS: dict[str, list[tuple[str, re.Pattern]]] = {
    "driver_season_stats": [("avg_finish", rx(r"average|avg|mean|typically")),
                            ("podiums", rx(r"podium|top (3|three)")),
                            ("wins", rx(r"\bwins?\b|\bwon\b|victor")),
                            ("points", rx(r"points?|scor"))],
    "driver_circuit_record": [("avg_finish", rx(r"average|avg|mean|typically")),
                              ("podiums", rx(r"podium|top (3|three)")),
                              ("starts", rx(r"\bstarts?\b|how many (times|races)\b.*\b(race|raced|drive|drove|start)|raced")),
                              ("wins", rx(r"\bwins?\b|\bwon\b|victor"))],
    "driver_career": [("first_last_win", rx(r"first (win|victory)|maiden|when did\b.*\bfirst|"
                                            r"(last|latest|most recent|previous) (win|victory|time\b.*\bwon)|"
                                            r"last time\b.*\bw[oi]n|when\b.*\blast\b.*\bw[oi]n|race\b.*\bwon last")),
                      ("poles", rx(r"pole")),
                      ("podiums", rx(r"podium|top (3|three)")),
                      ("wins", rx(r"\bwins?\b|\bwon\b|victor"))],
    "constructor_performance": [("reliability", rx(r"reliab|dnf|retire|finish rate|mechanical|how often\b.*\bfinish")),
                                ("podiums", rx(r"podium|top (3|three)")),
                                ("wins", rx(r"\bwins?\b|\bwon\b|victor")),
                                ("points", rx(r"points?|scor"))],
    "teammate_h2h": [("outqualified", rx(r"out-?qualif|qualif\w* ahead|better in qualif")),
                     ("points", rx(r"points?|scor")),
                     ("shared_races", rx(r"how many (races|times)\b.*\b(together|teammates?|same team)|shared races|races together")),
                     ("finished_ahead", rx(r"ahead|beat|in front|higher|better|more often"))],
    "race_result": [("fastest_lap", rx(r"fastest lap")),
                    ("dnfs", rx(r"dnf|retire|did not finish|didn't finish|crash")),
                    ("podium", rx(r"podium|top (3|three)|who finished (first|second|third)|full result")),
                    ("winner", rx(r"won|winner|victor|first place"))],
    "circuit_info": [("location", rx(r"where|located|location|(which|what) (city|country)|country|city|tell me about")),
                     ("most_wins", rx(r"most (wins|successful|victories)|won the most|who has won")),
                     ("first_last_year", rx(r"first|last|when was|since when|latest|most recent")),
                     ("races_held", rx(r"how many|held|hosted|number of"))],
    "qualifying_grid": [("grid_gain", rx(r"gained|places|positions gained|climbed|grid to finish|from the back|overt")),
                        ("pole", rx(r"start(ed|ing)? (first|on pole|at the front|from pole)|front of the grid")),
                        ("q3_appearances", rx(r"\bq3\b")),
                        ("pole_count", rx(r"how many poles|number of poles|poles did|poles in")),
                        ("pole", rx(r"pole"))],
    "pit_stops": [("team_avg", rx(r"\b(team|constructor|crew)s?\b|slowest|which team")),
                  ("fastest_stop", rx(r"fastest|quickest|shortest|best stop")),
                  ("avg_stops", rx(r"average|avg|per driver|mean")),
                  ("driver_stops", rx(r"how many (pit )?stops did|stops did|number of stops"))],
    "season_history": [("team_changes", rx(r"changed|switched|moved|team changes|swap")),
                       ("points_leader", rx(r"topped|standings|champion|title")),
                       ("drivers_count", rx(r"how many drivers|number of drivers|drivers (raced|competed|took part)")),
                       ("races_count", rx(r"how many races|number of races|calendar|rounds")),
                       ("points_leader", rx(r"champion|title|leader|led|most points|won the (championship|title)"))],
}


@dataclass
class RuleResult:
    label: str | None
    metric: str | None
    scores: dict[str, float]
    evidence: dict[str, list[str]] = field(default_factory=dict)
    needs_rephrase: bool = False

    def to_intent_result(self) -> IntentResult:
        ranked = sorted(self.scores.items(), key=lambda kv: -kv[1]) + [(None, 0.0)] * 2
        (b, bs), (s, ss) = ranked[0], ranked[1]
        return IntentResult(label=None if self.needs_rephrase else self.label,
                            score=_squash(bs), second_label=s, second_score=_squash(ss),
                            method="rules", needs_rephrase=self.needs_rephrase)


def _squash(x: float) -> float:
    """Raw points -> 0..1 so the score is comparable in the UI (not a probability)."""
    return round(x / (x + 3.0), 3) if x > 0 else 0.0


# ---------------------------------------------------------------------------- classifier
def classify_rules(message: str, mentions: Mentions | None = None) -> RuleResult:
    m = mentions or extract_mentions(message)
    t = strip_accents(message).lower()
    has = {k: bool(p.search(t)) for k, p in W.items()}
    n_drv, team, circ, race = len(m.drivers), bool(m.constructors), bool(m.circuits), bool(m.races)
    timed = m.season is not None or bool(m.year_from or m.year_to)
    future = any(y > LAST_SEASON for y in m.years)

    score: dict[str, float] = defaultdict(float)
    why: dict[str, list[str]] = defaultdict(list)

    def add(intent: str, pts: float, reason: str) -> None:
        score[intent] += pts
        why[intent].append(f"+{pts:g} {reason}")

    # --- out of scope (rule evidence only, never similarity)
    if has["non_f1"]:
        add("out_of_scope", 6, "non-F1 / not-in-graph topic word")
    if future:
        add("out_of_scope", 6, f"season after {LAST_SEASON} (not in the data)")
    if not has["f1"] and not m.has_f1_entity and not m.years:
        add("out_of_scope", 4, "no F1 vocabulary and no F1 entity")

    # --- podium prediction
    if has["predict"]:
        add("podium_prediction", 5, "prediction wording")
        if n_drv and (race or m.grid or m.qualifying_position):
            add("podium_prediction", 2, "driver + race/grid given")

    # --- pit stops
    if has["pit"]:
        add("pit_stops", 4, "pit/stop wording")
        if race:
            add("pit_stops", 1, "race given")

    # --- qualifying & grid
    if has["quali"]:
        add("qualifying_grid", 3, "pole/qualifying/grid wording")
        if race or (n_drv and timed) or (circ and timed):
            add("qualifying_grid", 1.5, "race or driver/circuit + season")
        if n_drv and not timed and not race and has["career"]:
            add("driver_career", 3, "career poles (no season)")

    # --- head to head
    if n_drv >= 2:
        add("teammate_h2h", 4, "two drivers named")
    if has["h2h"] and n_drv >= 1:
        add("teammate_h2h", 2, "comparison wording")

    # --- race result
    if race:
        add("race_result", 2, "race named")
        if has["result"]:
            add("race_result", 3, "winner/podium/result wording")
    elif (has["result"] and m.season is not None and not n_drv and not re.search(r"\bmost\b", t)
          and (circ or re.search(r"\b(grand prix|gp|race|f1|formula)\b", t))):
        # "who won the 2019 grand prix": a race question with the race missing -> ask "Which race?"
        # (with a circuit, "who won at Monza in 2021", the race is derived from circuit + season)
        add("race_result", 3.5, "winner/result wording + season, race not named")

    # --- circuit info
    if circ and not n_drv and not race:
        add("circuit_info", 2, "circuit, no driver/race")
        if has["circuit_q"]:
            add("circuit_info", 2.5, "where/held/first/most-wins wording")

    # --- driver at a circuit
    if n_drv == 1 and circ and not race:
        add("driver_circuit_record", 4, "one driver + circuit")
        if has["driver_metric"]:
            add("driver_circuit_record", 1, "driver metric wording")

    # --- driver season stats
    if (n_drv == 1 or m.pronoun_driver) and m.season is not None and not circ and not race:
        add("driver_season_stats", 3, "driver + season")
        if has["driver_metric"]:
            add("driver_season_stats", 1.5, "points/wins/podiums wording")

    # --- driver career
    if n_drv == 1 and not timed and not circ and not race:
        add("driver_career", 2, "one driver, no season/circuit/race")
        if has["career"]:
            add("driver_career", 2, "career/total/first-win wording")
        if has["driver_metric"] or "pole" in t:
            add("driver_career", 1, "career metric wording")

    # --- constructor performance
    if team and not n_drv:
        add("constructor_performance", 2, "constructor named")
        if timed:
            add("constructor_performance", 1.5, "season or range")
        if has["team_metric"]:
            add("constructor_performance", 1.5, "points/wins/reliability wording")

    # --- season history
    if has["season_q"] and not n_drv and not team and not circ and not race:
        add("season_history", 3, "champion/drivers/teams/races-per-season wording")
        if timed:
            add("season_history", 1.5, "season or range")
    if has["team_word"] and has["season_q"] and not n_drv and not team:
        add("season_history", 0.5, "team-changes wording")

    if not score:
        return RuleResult(None, None, {}, {}, needs_rephrase=True)
    ranked = sorted(score.items(), key=lambda kv: -kv[1])
    best, best_pts = ranked[0]
    second_pts = ranked[1][1] if len(ranked) > 1 else 0.0
    rephrase = best_pts < MIN_SCORE or (best_pts - second_pts) < MIN_MARGIN
    metric = None if rephrase else detect_metric(best, t)
    return RuleResult(best, metric, dict(score), dict(why), needs_rephrase=rephrase)


def detect_metric(intent: str, text: str) -> str | None:
    if not METRICS.get(intent):
        return None
    for metric, pat in METRIC_PATTERNS.get(intent, []):
        if pat.search(text):
            return metric
    return METRICS[intent][0]              # default metric for the intent
