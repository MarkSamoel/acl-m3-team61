"""
templates.py - the parameterised Cypher library (brief Section 2). The LLM never writes Cypher.

Milestone 2 schema (unchanged, see kg/Create_kg.py):
  (:Result)-[:FOR_RACE]->(:Race)       (:Result)-[:BY_DRIVER]->(:Driver)
  (:Result)-[:FOR_CONSTRUCTOR]->(:Constructor)   (:Result)-[:HAS_STATUS]->(:Status)
  (:Qualifying)-[:FOR_RACE|BY_DRIVER|FOR_CONSTRUCTOR]->(...)
  (:PitStop)-[:FOR_RACE|BY_DRIVER]->(...)
  (:Race)-[:AT_CIRCUIT]->(:Circuit)    (:Race)-[:IN_SEASON]->(:Season)

Rules every template follows:
  * user values only enter as $parameters (never string-concatenated);
  * every template ends with an aggregation or a LIMIT;
  * named columns; ID columns (…Id) are kept for the subgraph drawing and hidden from the LLM;
  * one template per (intent, metric): 10 question types x 4 metrics = 40, plus 3 pre-race fact
    templates for the prediction explainer (strictly before the scored race's date).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

# --------------------------------------------------------------------------- shared fragments
DRIVER = "d.forename + ' ' + d.surname"
# Optional time filters on the Race alias `ra`. Unused filters are passed as null.
YEARS = ("($season IS NULL OR ra.year = $season) AND ($year_from IS NULL OR ra.year >= $year_from) "
         "AND ($year_to IS NULL OR ra.year <= $year_to) AND ($before_year IS NULL OR ra.year < $before_year) "
         "AND ($before_date IS NULL OR ra.date < date($before_date))")

NON_STARTS = ["Did not qualify", "Did not prequalify", "Withdrew", "Did not start", "Excluded"]
NON_TECHNICAL = ["Accident", "Collision", "Spun off", "Collision damage", "Disqualified",
                 "Driver unwell", "Injured", "Injury", "Fatal accident", "Physical", "Illness",
                 "Not classified", "Retired", "Underweight", "Safety concerns", "Eye injury", "Did not finish"]

SCOPE = {
    "points": "Points are summed from Grand Prix results in the graph (1950-2024). Sprint-race points "
              "are not in the graph, so totals from 2021 on can be lower than official standings.",
    "results": "Counts come from Grand Prix results in the graph (1950-2024 seasons).",
    "pole": "Qualifying records exist mainly from 1994 on; 'started P1' uses the race starting grid "
            "(after penalties), which exists for every season.",
    "pits": "Pit-stop data exists only from the 2011 season on. Durations are pit-lane times.",
    "pits_team": "Pit-stop data exists only from 2011 on. Stops of 60 s or more (red flags, repairs) "
                 "are left out of the team averages.",
    "reliability": "Non-starters (did not qualify / start, withdrew) are excluded. 'Technical' "
                   "retirements are all non-classified results except accidents, collisions, spins, "
                   "disqualifications and driver-related reasons.",
    "teammates": "Only races where both drivers drove for the same constructor are compared.",
}


@dataclass
class Template:
    id: str
    cypher: str
    say: Callable[[list[dict]], str]                     # deterministic fallback sentence
    scope: str = SCOPE["results"]
    graph: dict | None = None                            # subgraph spec (graphical results only)
    empty_when: Callable[[list[dict]], bool] = field(default=lambda rows: not rows)


def _first(rows, k, default=None):
    return rows[0].get(k, default) if rows else default


def _pct(a, b):
    return f"{100 * a / b:.1f}%" if b else "n/a"


_POS_TEXT = {"R": "retired", "D": "was disqualified", "W": "withdrew (did not start)", "N": "was not classified",
             "E": "was excluded", "F": "failed to qualify"}


def finish_words(pos_text) -> str:
    """Result.positionText -> words: '1' -> 'finished P1', 'R' -> 'retired'."""
    if pos_text is None:
        return "has no recorded finish"
    return f"finished P{pos_text}" if str(pos_text).isdigit() else _POS_TEXT.get(str(pos_text), f"finished {pos_text}")


def dur(d) -> str:
    """PitStop.duration: '22.146' -> '22.146 s'; '34:08.376' (red-flag period) stays as min:s."""
    return f"{d} (min:s, includes a stoppage)" if ":" in str(d) else f"{d} s"


# --------------------------------------------------------------------------- 1 driver_season_stats
_DS = f"""
MATCH (d:Driver {{driverId: $driverId}})<-[:BY_DRIVER]-(res:Result)-[:FOR_RACE]->(ra:Race)-[:IN_SEASON]->(s:Season {{year: $season}})
RETURN {DRIVER} AS driver, s.year AS season, count(res) AS races, {{agg}}
"""
T: dict[tuple[str, str], Template] = {}

T["driver_season_stats", "points"] = Template(
    "driver_season_stats.points", _DS.replace("{agg}", "sum(coalesce(res.points, 0)) AS points"),
    lambda r: f"{_first(r,'driver')} scored {_first(r,'points')} points in {_first(r,'races')} races in {_first(r,'season')}.",
    SCOPE["points"])
T["driver_season_stats", "wins"] = Template(
    "driver_season_stats.wins",
    _DS.replace("{agg}", "sum(CASE WHEN res.position = 1 THEN 1 ELSE 0 END) AS wins"),
    lambda r: f"{_first(r,'driver')} won {_first(r,'wins')} of {_first(r,'races')} races in {_first(r,'season')}.")
T["driver_season_stats", "podiums"] = Template(
    "driver_season_stats.podiums",
    _DS.replace("{agg}", "sum(CASE WHEN res.position <= 3 THEN 1 ELSE 0 END) AS podiums"),
    lambda r: f"{_first(r,'driver')} had {_first(r,'podiums')} podiums in {_first(r,'races')} races in {_first(r,'season')}.")
T["driver_season_stats", "avg_finish"] = Template(
    "driver_season_stats.avg_finish",
    _DS.replace("{agg}", "round(avg(res.position), 2) AS avg_finish, count(res.position) AS classified_finishes, "
                         "min(res.position) AS best_finish"),
    lambda r: (f"{_first(r,'driver')} averaged P{_first(r,'avg_finish')} over {_first(r,'classified_finishes')} "
               f"classified finishes ({_first(r,'races')} races) in {_first(r,'season')}; best finish P{_first(r,'best_finish')}."),
    SCOPE["results"] + " The average uses classified finishes only (retirements excluded).")

# --------------------------------------------------------------------------- 2 driver_circuit_record
_DC = f"""
MATCH (d:Driver {{driverId: $driverId}})<-[:BY_DRIVER]-(res:Result)-[:FOR_RACE]->(ra:Race)-[:AT_CIRCUIT]->(c:Circuit {{circuitId: $circuitId}})
WHERE {YEARS}
WITH d, c, res, ra ORDER BY ra.date
RETURN {DRIVER} AS driver, c.circuit_name AS circuit, count(res) AS starts, {{agg}}
"""
_no_starts = lambda rows: not rows or not rows[0].get("starts")  # noqa: E731
T["driver_circuit_record", "wins"] = Template(
    "driver_circuit_record.wins",
    _DC.replace("{agg}", "sum(CASE WHEN res.position = 1 THEN 1 ELSE 0 END) AS wins, "
                         "collect(CASE WHEN res.position = 1 THEN ra.year END) AS win_years"),
    lambda r: (f"{_first(r,'driver')} won {_first(r,'wins')} times at {_first(r,'circuit')} in {_first(r,'starts')} starts"
               + (f" ({', '.join(map(str, _first(r,'win_years')))})." if _first(r, 'win_years') else ".")),
    empty_when=_no_starts)
T["driver_circuit_record", "podiums"] = Template(
    "driver_circuit_record.podiums",
    _DC.replace("{agg}", "sum(CASE WHEN res.position <= 3 THEN 1 ELSE 0 END) AS podiums, "
                         "collect(CASE WHEN res.position <= 3 THEN ra.year END) AS podium_years"),
    lambda r: f"{_first(r,'driver')} reached the podium {_first(r,'podiums')} times at {_first(r,'circuit')} in {_first(r,'starts')} starts.",
    empty_when=_no_starts)
T["driver_circuit_record", "starts"] = Template(
    "driver_circuit_record.starts",
    _DC.replace("{agg}", "min(ra.year) AS first_year, max(ra.year) AS last_year"),
    lambda r: (f"{_first(r,'driver')} raced {_first(r,'starts')} times at {_first(r,'circuit')}, "
               f"from {_first(r,'first_year')} to {_first(r,'last_year')}."),
    empty_when=_no_starts)
T["driver_circuit_record", "avg_finish"] = Template(
    "driver_circuit_record.avg_finish",
    _DC.replace("{agg}", "round(avg(res.position), 2) AS avg_finish, count(res.position) AS classified_finishes, "
                         "min(res.position) AS best_finish"),
    lambda r: (f"{_first(r,'driver')} averaged P{_first(r,'avg_finish')} at {_first(r,'circuit')} over "
               f"{_first(r,'classified_finishes')} classified finishes ({_first(r,'starts')} starts); best P{_first(r,'best_finish')}."),
    SCOPE["results"] + " The average uses classified finishes only.", empty_when=_no_starts)

# --------------------------------------------------------------------------- 3 driver_career
_CAR = f"""
MATCH (d:Driver {{driverId: $driverId}})<-[:BY_DRIVER]-(res:Result)-[:FOR_RACE]->(ra:Race)
WHERE {YEARS}
RETURN {DRIVER} AS driver, count(res) AS starts, min(ra.year) AS first_season, max(ra.year) AS last_season, {{agg}}
"""
T["driver_career", "wins"] = Template(
    "driver_career.wins", _CAR.replace("{agg}", "sum(CASE WHEN res.position = 1 THEN 1 ELSE 0 END) AS wins"),
    lambda r: f"{_first(r,'driver')} won {_first(r,'wins')} races from {_first(r,'starts')} starts ({_first(r,'first_season')}-{_first(r,'last_season')}).",
    empty_when=_no_starts)
T["driver_career", "poles"] = Template(
    "driver_career.poles", _CAR.replace("{agg}", "sum(CASE WHEN res.grid = 1 THEN 1 ELSE 0 END) AS started_p1"),
    lambda r: f"{_first(r,'driver')} started from P1 on the grid {_first(r,'started_p1')} times in {_first(r,'starts')} starts.",
    SCOPE["pole"], empty_when=_no_starts)
T["driver_career", "podiums"] = Template(
    "driver_career.podiums", _CAR.replace("{agg}", "sum(CASE WHEN res.position <= 3 THEN 1 ELSE 0 END) AS podiums"),
    lambda r: f"{_first(r,'driver')} finished on the podium {_first(r,'podiums')} times in {_first(r,'starts')} starts.",
    empty_when=_no_starts)
T["driver_career", "first_last_win"] = Template(
    "driver_career.first_last_win",
    f"""
MATCH (d:Driver {{driverId: $driverId}})<-[:BY_DRIVER]-(res:Result {{position: 1}})-[:FOR_RACE]->(ra:Race)
WHERE {YEARS}
WITH d, res, ra ORDER BY ra.date
WITH d, collect({{race: ra.name, year: ra.year, date: toString(ra.date), raceId: ra.raceId, resultId: res.resultId}}) AS w
UNWIND [['first', w[0]], ['most recent', w[-1]]] AS pick
RETURN {DRIVER} AS driver, size(w) AS total_wins, pick[0] AS which, pick[1].race AS race, pick[1].year AS year,
       pick[1].date AS date, pick[1].raceId AS raceId, pick[1].resultId AS resultId, d.driverId AS driverId
LIMIT 2
""",
    lambda r: (f"{_first(r,'driver')} has {_first(r,'total_wins')} wins: the first at the {r[0]['year']} {r[0]['race']}, "
               f"the most recent at the {r[-1]['year']} {r[-1]['race']}.") if r else "",
    graph={"nodes": {"res": ("Result", "resultId", "which"), "ra": ("Race", "raceId", "race"),
                     "d": ("Driver", "driverId", "driver")},
           "edges": [("res", "FOR_RACE", "ra"), ("res", "BY_DRIVER", "d")]})

# --------------------------------------------------------------------------- 4 constructor_performance
_CP = f"""
MATCH (c:Constructor {{constructorId: $constructorId}})<-[:FOR_CONSTRUCTOR]-(res:Result)-[:FOR_RACE]->(ra:Race)
WHERE {YEARS}
RETURN c.constructor_name AS constructor, min(ra.year) AS from_year, max(ra.year) AS to_year,
       count(DISTINCT ra) AS races, count(res) AS car_entries, {{agg}}
"""
_no_races = lambda rows: not rows or not rows[0].get("races")  # noqa: E731
T["constructor_performance", "points"] = Template(
    "constructor_performance.points", _CP.replace("{agg}", "sum(coalesce(res.points, 0)) AS points"),
    lambda r: f"{_first(r,'constructor')} scored {_first(r,'points')} points in {_first(r,'races')} races ({_first(r,'from_year')}-{_first(r,'to_year')}).",
    SCOPE["points"], empty_when=_no_races)
T["constructor_performance", "wins"] = Template(
    "constructor_performance.wins", _CP.replace("{agg}", "sum(CASE WHEN res.position = 1 THEN 1 ELSE 0 END) AS wins"),
    lambda r: f"{_first(r,'constructor')} won {_first(r,'wins')} of {_first(r,'races')} races ({_first(r,'from_year')}-{_first(r,'to_year')}).",
    empty_when=_no_races)
T["constructor_performance", "podiums"] = Template(
    "constructor_performance.podiums", _CP.replace("{agg}", "sum(CASE WHEN res.position <= 3 THEN 1 ELSE 0 END) AS podiums"),
    lambda r: f"{_first(r,'constructor')} scored {_first(r,'podiums')} podiums in {_first(r,'races')} races ({_first(r,'from_year')}-{_first(r,'to_year')}).",
    empty_when=_no_races)
T["constructor_performance", "reliability"] = Template(
    "constructor_performance.reliability",
    f"""
MATCH (c:Constructor {{constructorId: $constructorId}})<-[:FOR_CONSTRUCTOR]-(res:Result)-[:FOR_RACE]->(ra:Race),
      (res)-[:HAS_STATUS]->(st:Status)
WHERE {YEARS} AND NOT st.status IN $non_starts
WITH c, ra, res, st
RETURN c.constructor_name AS constructor, min(ra.year) AS from_year, max(ra.year) AS to_year,
       count(res) AS starts,
       sum(CASE WHEN res.position IS NOT NULL THEN 1 ELSE 0 END) AS classified_finishes,
       sum(CASE WHEN res.position IS NULL AND NOT st.status IN $non_technical THEN 1 ELSE 0 END) AS technical_retirements,
       sum(CASE WHEN res.position IS NULL AND st.status IN $non_technical THEN 1 ELSE 0 END) AS other_retirements,
       round(100.0 * sum(CASE WHEN res.position IS NOT NULL THEN 1 ELSE 0 END) / count(res), 1) AS finish_rate_pct,
       round(100.0 * sum(CASE WHEN res.position IS NULL AND NOT st.status IN $non_technical THEN 1 ELSE 0 END) / count(res), 1) AS technical_retirement_rate_pct
""",
    lambda r: (f"{_first(r,'constructor')} ({_first(r,'from_year')}-{_first(r,'to_year')}): {_first(r,'starts')} starts, "
               f"{_first(r,'classified_finishes')} classified finishes ({_first(r,'finish_rate_pct')}%), "
               f"{_first(r,'technical_retirements')} technical retirements ({_first(r,'technical_retirement_rate_pct')}%) "
               f"and {_first(r,'other_retirements')} other retirements."),
    SCOPE["reliability"], empty_when=lambda rows: not rows or not rows[0].get("starts"))

# --------------------------------------------------------------------------- 5 teammate_h2h
_H2H_RES = f"""
MATCH (d:Driver {{driverId: $driverId}})<-[:BY_DRIVER]-(r1:Result)-[:FOR_RACE]->(ra:Race)<-[:FOR_RACE]-(r2:Result)-[:BY_DRIVER]->(d2:Driver {{driverId: $driver2Id}}),
      (r1)-[:FOR_CONSTRUCTOR]->(c:Constructor)<-[:FOR_CONSTRUCTOR]-(r2)
WHERE {YEARS} AND ($constructorId IS NULL OR c.constructorId = $constructorId)
RETURN {DRIVER} AS driver_a, d2.forename + ' ' + d2.surname AS driver_b, collect(DISTINCT c.constructor_name) AS teams,
       min(ra.year) AS from_year, max(ra.year) AS to_year, count(ra) AS shared_races, {{agg}}
"""
_no_shared = lambda rows: not rows or not rows[0].get("shared_races")  # noqa: E731
T["teammate_h2h", "finished_ahead"] = Template(
    "teammate_h2h.finished_ahead",
    _H2H_RES.replace("{agg}", "sum(CASE WHEN r1.positionOrder < r2.positionOrder THEN 1 ELSE 0 END) AS a_finished_ahead, "
                              "sum(CASE WHEN r2.positionOrder < r1.positionOrder THEN 1 ELSE 0 END) AS b_finished_ahead"),
    lambda r: (f"In {_first(r,'shared_races')} races as teammates ({', '.join(_first(r,'teams') or [])}, {_first(r,'from_year')}-{_first(r,'to_year')}), "
               f"{_first(r,'driver_a')} finished ahead {_first(r,'a_finished_ahead')} times and {_first(r,'driver_b')} {_first(r,'b_finished_ahead')} times."),
    SCOPE["teammates"] + " 'Ahead' uses the official classification order, retirements included.", empty_when=_no_shared)
T["teammate_h2h", "shared_races"] = Template(
    "teammate_h2h.shared_races",
    _H2H_RES.replace("{agg}", "collect(DISTINCT ra.year) AS seasons"),
    lambda r: (f"{_first(r,'driver_a')} and {_first(r,'driver_b')} were teammates in {_first(r,'shared_races')} races "
               f"({', '.join(_first(r,'teams') or [])}; seasons {', '.join(map(str, sorted(_first(r,'seasons') or [])))})."),
    SCOPE["teammates"], empty_when=_no_shared)
T["teammate_h2h", "points"] = Template(
    "teammate_h2h.points",
    _H2H_RES.replace("{agg}", "sum(coalesce(r1.points, 0)) AS a_points, sum(coalesce(r2.points, 0)) AS b_points"),
    lambda r: (f"As teammates ({_first(r,'shared_races')} races), {_first(r,'driver_a')} scored {_first(r,'a_points')} points "
               f"and {_first(r,'driver_b')} {_first(r,'b_points')}."),
    SCOPE["teammates"] + " " + SCOPE["points"], empty_when=_no_shared)
T["teammate_h2h", "outqualified"] = Template(
    "teammate_h2h.outqualified",
    f"""
MATCH (d:Driver {{driverId: $driverId}})<-[:BY_DRIVER]-(q1:Qualifying)-[:FOR_RACE]->(ra:Race)<-[:FOR_RACE]-(q2:Qualifying)-[:BY_DRIVER]->(d2:Driver {{driverId: $driver2Id}}),
      (q1)-[:FOR_CONSTRUCTOR]->(c:Constructor)<-[:FOR_CONSTRUCTOR]-(q2)
WHERE {YEARS} AND ($constructorId IS NULL OR c.constructorId = $constructorId)
RETURN {DRIVER} AS driver_a, d2.forename + ' ' + d2.surname AS driver_b, collect(DISTINCT c.constructor_name) AS teams,
       min(ra.year) AS from_year, max(ra.year) AS to_year, count(ra) AS shared_races,
       sum(CASE WHEN q1.position < q2.position THEN 1 ELSE 0 END) AS a_qualified_ahead,
       sum(CASE WHEN q2.position < q1.position THEN 1 ELSE 0 END) AS b_qualified_ahead
""",
    lambda r: (f"In {_first(r,'shared_races')} qualifying sessions as teammates, {_first(r,'driver_a')} out-qualified "
               f"{_first(r,'driver_b')} {_first(r,'a_qualified_ahead')} times, and {_first(r,'driver_b')} won {_first(r,'b_qualified_ahead')}."),
    SCOPE["teammates"] + " " + SCOPE["pole"], empty_when=_no_shared)

# --------------------------------------------------------------------------- 6 race_result (graphical)
_RACE_GRAPH = {"nodes": {"res": ("Result", "resultId", "position"), "ra": ("Race", "raceId", "race"),
                         "d": ("Driver", "driverId", "driver"), "c": ("Constructor", "constructorId", "constructor")},
               "edges": [("res", "FOR_RACE", "ra"), ("res", "BY_DRIVER", "d"), ("res", "FOR_CONSTRUCTOR", "c")]}
_RR = f"""
MATCH (ra:Race {{raceId: $raceId}})<-[:FOR_RACE]-(res:Result)-[:BY_DRIVER]->(d:Driver), (res)-[:FOR_CONSTRUCTOR]->(c:Constructor)
{{where}}
RETURN ra.name AS race, ra.year AS year, toString(ra.date) AS date, res.positionText AS position, {DRIVER} AS driver,
       c.constructor_name AS constructor, {{cols}},
       res.resultId AS resultId, ra.raceId AS raceId, d.driverId AS driverId, c.constructorId AS constructorId
{{tail}}
"""


def _rr(where, cols, tail):
    return _RR.replace("{where}", where).replace("{cols}", cols).replace("{tail}", tail)


T["race_result", "winner"] = Template(
    "race_result.winner",
    _rr("WHERE res.positionOrder = 1", "res.laps AS laps, res.time AS race_time, res.grid AS grid", "LIMIT 1"),
    lambda r: (f"{_first(r,'driver')} ({_first(r,'constructor')}) won the {_first(r,'year')} {_first(r,'race')}"
               f", starting from P{_first(r,'grid')}."),
    graph={**_RACE_GRAPH, "nodes": {**_RACE_GRAPH["nodes"]}})
T["race_result", "podium"] = Template(
    "race_result.podium",
    _rr("WHERE res.positionOrder <= 3", "res.positionOrder AS finish_order, res.time AS gap",
        "ORDER BY finish_order LIMIT 3"),
    lambda r: (f"{r[0]['year']} {r[0]['race']} podium: " +
               "; ".join(f"P{x['finish_order']} {x['driver']} ({x['constructor']})" for x in r) + ".") if r else "",
    graph=_RACE_GRAPH)
T["race_result", "fastest_lap"] = Template(
    "race_result.fastest_lap",
    _rr("WHERE res.rank = 1", "res.fastestLapTime AS fastest_lap_time, res.fastestLap AS on_lap, "
                              "res.fastestLapSpeed AS avg_speed_kph", "LIMIT 1"),
    lambda r: (f"{_first(r,'driver')} ({_first(r,'constructor')}) set the fastest lap of the {_first(r,'year')} {_first(r,'race')}: "
               f"{_first(r,'fastest_lap_time')} on lap {_first(r,'on_lap')}."),
    SCOPE["results"] + " Fastest-lap data exists only from 2004 on.", graph=_RACE_GRAPH)
T["race_result", "dnfs"] = Template(
    "race_result.dnfs",
    f"""
MATCH (ra:Race {{raceId: $raceId}})<-[:FOR_RACE]-(res:Result)-[:BY_DRIVER]->(d:Driver), (res)-[:FOR_CONSTRUCTOR]->(c:Constructor),
      (res)-[:HAS_STATUS]->(st:Status)
WHERE res.position IS NULL AND NOT st.status IN $non_starts
RETURN ra.name AS race, ra.year AS year, {DRIVER} AS driver, c.constructor_name AS constructor, st.status AS reason,
       res.laps AS laps_completed, res.resultId AS resultId, ra.raceId AS raceId, d.driverId AS driverId,
       c.constructorId AS constructorId, st.statusId AS statusId
ORDER BY laps_completed DESC LIMIT 25
""",
    lambda r: (f"{len(r)} driver{'s' if len(r) != 1 else ''} did not finish the {r[0]['year']} {r[0]['race']}: " +
               "; ".join(f"{x['driver']} ({x['reason']}, lap {x['laps_completed']})" for x in r) + ".") if r else "",
    SCOPE["results"] + " Non-classified finishers only; non-starters are excluded.",
    graph={"nodes": {**_RACE_GRAPH["nodes"], "st": ("Status", "statusId", "reason")},
           "edges": _RACE_GRAPH["edges"] + [("res", "HAS_STATUS", "st")]})

# --------------------------------------------------------------------------- 7 circuit_info
T["circuit_info", "location"] = Template(
    "circuit_info.location",
    """
MATCH (ci:Circuit {circuitId: $circuitId})
RETURN ci.circuit_name AS circuit, ci.circuit_loc AS location, ci.circuit_country AS country,
       ci.lat AS latitude, ci.lng AS longitude, ci.alt AS altitude_m
LIMIT 1
""",
    lambda r: f"{_first(r,'circuit')} is in {_first(r,'location')}, {_first(r,'country')}.",
    "Circuit facts from the graph's Circuit node.")
_CI = f"""
MATCH (ci:Circuit {{circuitId: $circuitId}})<-[:AT_CIRCUIT]-(ra:Race)
WHERE {YEARS}
WITH ci, ra ORDER BY ra.date
WITH ci, collect(ra) AS rs
RETURN ci.circuit_name AS circuit, size(rs) AS races_held, {{cols}}
"""
_no_held = lambda rows: not rows or not rows[0].get("races_held")  # noqa: E731
T["circuit_info", "races_held"] = Template(
    "circuit_info.races_held",
    _CI.replace("{cols}", "reduce(acc = [], r IN rs | CASE WHEN r.name IN acc THEN acc ELSE acc + r.name END)[..5] AS grand_prix_names"),
    lambda r: f"{_first(r,'circuit')} has hosted {_first(r,'races_held')} championship races ({', '.join(_first(r,'grand_prix_names') or [])}).",
    empty_when=_no_held)
T["circuit_info", "first_last_year"] = Template(
    "circuit_info.first_last_year",
    _CI.replace("{cols}", "rs[0].year AS first_year, rs[0].name AS first_race, rs[-1].year AS last_year, rs[-1].name AS last_race"),
    lambda r: (f"{_first(r,'circuit')} first hosted a race in {_first(r,'first_year')} ({_first(r,'first_race')}) "
               f"and most recently in {_first(r,'last_year')} ({_first(r,'last_race')})."),
    empty_when=_no_held)
T["circuit_info", "most_wins"] = Template(
    "circuit_info.most_wins",
    f"""
MATCH (ci:Circuit {{circuitId: $circuitId}})<-[:AT_CIRCUIT]-(ra:Race)<-[:FOR_RACE]-(res:Result {{positionOrder: 1}})-[:BY_DRIVER]->(d:Driver)
WHERE {YEARS}
WITH ci, d, count(res) AS wins, collect(ra.year) AS years
RETURN ci.circuit_name AS circuit, {DRIVER} AS driver, wins, years
ORDER BY wins DESC, driver LIMIT 5
""",
    lambda r: (f"Most wins at {r[0]['circuit']}: " + "; ".join(f"{x['driver']} {x['wins']}" for x in r) + ".") if r else "")

# --------------------------------------------------------------------------- 8 qualifying_grid
T["qualifying_grid", "pole"] = Template(
    "qualifying_grid.pole",
    """
MATCH (ra:Race {raceId: $raceId})
OPTIONAL MATCH (ra)<-[:FOR_RACE]-(q:Qualifying {position: 1})-[:BY_DRIVER]->(qd:Driver)
OPTIONAL MATCH (ra)<-[:FOR_RACE]-(res:Result {grid: 1})-[:BY_DRIVER]->(gd:Driver)
WITH ra, q, qd, res, gd LIMIT 1
RETURN ra.name AS race, ra.year AS year, qd.forename + ' ' + qd.surname AS qualifying_p1,
       coalesce(q.q3, q.q2, q.q1) AS pole_lap, gd.forename + ' ' + gd.surname AS started_p1,
       res.positionText AS p1_starter_finish, q.qualifyId AS qualifyId, res.resultId AS resultId,
       ra.raceId AS raceId, qd.driverId AS driverId, gd.driverId AS driver2Id
LIMIT 1
""",
    lambda r: (f"{_first(r,'year')} {_first(r,'race')}: " +
               (f"{_first(r,'qualifying_p1')} took pole ({_first(r,'pole_lap')}). " if _first(r, 'qualifying_p1') else "") +
               (f"{_first(r,'started_p1')} started from P1 and {finish_words(_first(r,'p1_starter_finish'))}." if _first(r, 'started_p1') else "")),
    SCOPE["pole"],
    graph={"nodes": {"q": ("Qualifying", "qualifyId", "pole_lap"), "res": ("Result", "resultId", "p1_starter_finish"),
                     "ra": ("Race", "raceId", "race"), "qd": ("Driver", "driverId", "qualifying_p1"),
                     "gd": ("Driver", "driver2Id", "started_p1")},
           "edges": [("q", "FOR_RACE", "ra"), ("q", "BY_DRIVER", "qd"), ("res", "FOR_RACE", "ra"), ("res", "BY_DRIVER", "gd")]},
    empty_when=lambda rows: not rows or not (rows[0].get("qualifying_p1") or rows[0].get("started_p1")))
T["qualifying_grid", "grid_gain"] = Template(
    "qualifying_grid.grid_gain",
    _rr("WHERE res.grid > 0 AND res.position IS NOT NULL",
        "res.grid AS grid, res.position AS finish, res.grid - res.position AS places_gained",
        "ORDER BY places_gained DESC, finish LIMIT 5"),
    lambda r: (f"Biggest gains at the {r[0]['year']} {r[0]['race']}: " +
               "; ".join(f"{x['driver']} +{x['places_gained']} (P{x['grid']} to P{x['finish']})" for x in r) + ".") if r else "",
    SCOPE["results"] + " Pit-lane starters (grid 0) and non-classified drivers are excluded.", graph=_RACE_GRAPH)
T["qualifying_grid", "q3_appearances"] = Template(
    "qualifying_grid.q3_appearances",
    f"""
MATCH (d:Driver {{driverId: $driverId}})<-[:BY_DRIVER]-(q:Qualifying)-[:FOR_RACE]->(ra:Race)-[:IN_SEASON]->(s:Season {{year: $season}})
RETURN {DRIVER} AS driver, s.year AS season, count(q) AS qualifying_sessions,
       sum(CASE WHEN q.q3 IS NOT NULL THEN 1 ELSE 0 END) AS q3_appearances, min(q.position) AS best_qualifying
""",
    lambda r: (f"{_first(r,'driver')} reached Q3 {_first(r,'q3_appearances')} times in {_first(r,'qualifying_sessions')} "
               f"qualifying sessions in {_first(r,'season')} (best: P{_first(r,'best_qualifying')})."),
    "Q3 exists from 2006 on; before that the count is 0 by format, not by performance.")
T["qualifying_grid", "pole_count"] = Template(
    "qualifying_grid.pole_count",
    f"""
MATCH (d:Driver {{driverId: $driverId}})<-[:BY_DRIVER]-(res:Result)-[:FOR_RACE]->(ra:Race)-[:IN_SEASON]->(s:Season {{year: $season}})
OPTIONAL MATCH (d)<-[:BY_DRIVER]-(q:Qualifying {{position: 1}})-[:FOR_RACE]->(ra)
RETURN {DRIVER} AS driver, s.year AS season, count(DISTINCT ra) AS races,
       count(DISTINCT q) AS qualifying_p1, count(DISTINCT CASE WHEN res.grid = 1 THEN ra END) AS started_p1
""",
    lambda r: (f"In {_first(r,'season')}, {_first(r,'driver')} qualified P1 {_first(r,'qualifying_p1')} times and started "
               f"from P1 {_first(r,'started_p1')} times in {_first(r,'races')} races."),
    SCOPE["pole"])

# --------------------------------------------------------------------------- 9 pit_stops
_PIT_GRAPH = {"nodes": {"p": ("PitStop", "eventId", "duration_s"), "ra": ("Race", "raceId", "race"),
                        "d": ("Driver", "driverId", "driver")},
              "edges": [("p", "FOR_RACE", "ra"), ("p", "BY_DRIVER", "d")]}
T["pit_stops", "fastest_stop"] = Template(
    "pit_stops.fastest_stop",
    f"""
MATCH (ra:Race {{raceId: $raceId}})<-[:FOR_RACE]-(p:PitStop)-[:BY_DRIVER]->(d:Driver)
RETURN ra.name AS race, ra.year AS year, {DRIVER} AS driver, p.stop AS stop, p.lap AS lap, p.duration AS duration_s,
       p.eventId AS eventId, ra.raceId AS raceId, d.driverId AS driverId
ORDER BY p.milliseconds ASC LIMIT 5
""",
    lambda r: (f"Fastest pit stop at the {r[0]['year']} {r[0]['race']}: {r[0]['driver']}, {dur(r[0]['duration_s'])} "
               f"(stop {r[0]['stop']}, lap {r[0]['lap']}).") if r else "",
    SCOPE["pits"], graph=_PIT_GRAPH)
T["pit_stops", "avg_stops"] = Template(
    "pit_stops.avg_stops",
    """
MATCH (ra:Race {raceId: $raceId})<-[:FOR_RACE]-(p:PitStop)-[:BY_DRIVER]->(d:Driver)
WITH ra, d, count(p) AS stops
RETURN ra.name AS race, ra.year AS year, count(d) AS drivers_who_stopped, sum(stops) AS total_stops,
       round(avg(stops), 2) AS avg_stops_per_driver, max(stops) AS most_stops_by_one_driver
""",
    lambda r: (f"At the {_first(r,'year')} {_first(r,'race')}, {_first(r,'drivers_who_stopped')} drivers made {_first(r,'total_stops')} "
               f"stops: {_first(r,'avg_stops_per_driver')} per driver on average."),
    SCOPE["pits"] + " Drivers who never stopped are not counted.")
T["pit_stops", "driver_stops"] = Template(
    "pit_stops.driver_stops",
    f"""
MATCH (ra:Race {{raceId: $raceId}})<-[:FOR_RACE]-(p:PitStop)-[:BY_DRIVER]->(d:Driver {{driverId: $driverId}})
RETURN ra.name AS race, ra.year AS year, {DRIVER} AS driver, p.stop AS stop, p.lap AS lap, p.duration AS duration_s,
       p.eventId AS eventId, ra.raceId AS raceId, d.driverId AS driverId
ORDER BY stop LIMIT 10
""",
    lambda r: (f"{r[0]['driver']} made {len(r)} pit stops at the {r[0]['year']} {r[0]['race']}: " +
               "; ".join(f"lap {x['lap']} ({dur(x['duration_s'])})" for x in r) + ".") if r else "",
    SCOPE["pits"], graph=_PIT_GRAPH)
T["pit_stops", "team_avg"] = Template(
    "pit_stops.team_avg",
    """
MATCH (ra:Race {raceId: $raceId})<-[:FOR_RACE]-(p:PitStop)-[:BY_DRIVER]->(d:Driver)<-[:BY_DRIVER]-(res:Result)-[:FOR_RACE]->(ra),
      (res)-[:FOR_CONSTRUCTOR]->(c:Constructor)
WHERE p.milliseconds < 60000
RETURN ra.name AS race, ra.year AS year, c.constructor_name AS constructor, count(p) AS stops,
       round(avg(p.milliseconds) / 1000.0, 3) AS avg_stop_s
ORDER BY avg_stop_s LIMIT 10
""",
    lambda r: (f"Average pit-lane time by team at the {r[0]['year']} {r[0]['race']}: " +
               "; ".join(f"{x['constructor']} {x['avg_stop_s']} s ({x['stops']} stops)" for x in r) + ".") if r else "",
    SCOPE["pits_team"])

# --------------------------------------------------------------------------- 10 season_history
T["season_history", "points_leader"] = Template(
    "season_history.points_leader",
    f"""
MATCH (d:Driver)<-[:BY_DRIVER]-(res:Result)-[:FOR_RACE]->(ra:Race)-[:IN_SEASON]->(s:Season {{year: $season}})
WITH s, d, sum(coalesce(res.points, 0)) AS points, sum(CASE WHEN res.position = 1 THEN 1 ELSE 0 END) AS wins
RETURN s.year AS season, {DRIVER} AS driver, points, wins
ORDER BY points DESC, wins DESC LIMIT 5
""",
    lambda r: (f"{r[0]['season']} points leader: {r[0]['driver']} with {r[0]['points']} points; then " +
               ", ".join(f"{x['driver']} {x['points']}" for x in r[1:]) + ".") if r else "",
    SCOPE["points"])
T["season_history", "drivers_count"] = Template(
    "season_history.drivers_count",
    """
MATCH (d:Driver)<-[:BY_DRIVER]-(res:Result)-[:FOR_RACE]->(ra:Race)-[:IN_SEASON]->(s:Season {year: $season})
RETURN s.year AS season, count(DISTINCT d) AS drivers, count(DISTINCT ra) AS races
""",
    lambda r: f"{_first(r,'drivers')} different drivers took part in the {_first(r,'races')} races of {_first(r,'season')}.",
    SCOPE["results"] + " Counts every driver with at least one race entry.")
T["season_history", "team_changes"] = Template(
    "season_history.team_changes",
    f"""
MATCH (d:Driver)<-[:BY_DRIVER]-(r1:Result)-[:FOR_RACE]->(ra1:Race {{year: $year_from}}), (r1)-[:FOR_CONSTRUCTOR]->(c1:Constructor)
WITH d, r1, c1 ORDER BY ra1.date DESC
WITH d, collect([r1, c1])[0] AS last_from
MATCH (d)<-[:BY_DRIVER]-(r2:Result)-[:FOR_RACE]->(ra2:Race {{year: $year_to}}), (r2)-[:FOR_CONSTRUCTOR]->(c2:Constructor)
WITH d, last_from, r2, c2 ORDER BY ra2.date
WITH d, last_from, collect([r2, c2])[0] AS first_to
WHERE last_from[1] <> first_to[1]
RETURN {DRIVER} AS driver, last_from[1].constructor_name AS from_team, first_to[1].constructor_name AS to_team,
       $year_from AS from_season, $year_to AS to_season, d.driverId AS driverId,
       last_from[0].resultId AS resultId, first_to[0].resultId AS result2Id,
       last_from[1].constructorId AS constructorId, first_to[1].constructorId AS constructor2Id
ORDER BY driver LIMIT 30
""",
    lambda r: (f"Drivers who changed teams between {r[0]['from_season']} and {r[0]['to_season']}: " +
               "; ".join(f"{x['driver']} ({x['from_team']} to {x['to_team']})" for x in r) + ".") if r else "",
    SCOPE["results"] + " Compares each driver's team at their last race of the first season with their "
                       "first race of the second season (drivers present in both seasons only).",
    graph={"nodes": {"d": ("Driver", "driverId", "driver"), "r1": ("Result", "resultId", "from_season"),
                     "r2": ("Result", "result2Id", "to_season"), "c1": ("Constructor", "constructorId", "from_team"),
                     "c2": ("Constructor", "constructor2Id", "to_team")},
           "edges": [("r1", "BY_DRIVER", "d"), ("r2", "BY_DRIVER", "d"), ("r1", "FOR_CONSTRUCTOR", "c1"),
                     ("r2", "FOR_CONSTRUCTOR", "c2")]})
T["season_history", "races_count"] = Template(
    "season_history.races_count",
    """
MATCH (ra:Race)-[:IN_SEASON]->(s:Season {year: $season})
WITH s, ra ORDER BY ra.date
WITH s, collect(ra) AS rs
RETURN s.year AS season, size(rs) AS races, rs[0].name AS first_race, toString(rs[0].date) AS first_date,
       rs[-1].name AS last_race, toString(rs[-1].date) AS last_date
""",
    lambda r: (f"The {_first(r,'season')} season had {_first(r,'races')} races, from the {_first(r,'first_race')} "
               f"({_first(r,'first_date')}) to the {_first(r,'last_race')} ({_first(r,'last_date')})."),
    "Championship Grand Prix rounds in the graph (sprint races are not separate races).",
    empty_when=lambda rows: not rows or not rows[0].get("races"))

# --------------------------------------------------------------------------- pre-race facts (prediction)
FACTS: dict[str, Template] = {
    "driver_at_circuit": Template(
        "facts.driver_at_circuit",
        f"""
MATCH (d:Driver {{driverId: $driverId}})<-[:BY_DRIVER]-(res:Result)-[:FOR_RACE]->(ra:Race)-[:AT_CIRCUIT]->(c:Circuit {{circuitId: $circuitId}})
WHERE ra.date < date($before_date)
RETURN {DRIVER} AS driver, c.circuit_name AS circuit, count(res) AS starts,
       sum(CASE WHEN res.position = 1 THEN 1 ELSE 0 END) AS wins,
       sum(CASE WHEN res.position <= 3 THEN 1 ELSE 0 END) AS podiums, min(res.position) AS best_finish
""",
        lambda r: (f"Before this race, {_first(r,'driver')} had {_first(r,'starts')} starts at {_first(r,'circuit')}: "
                   f"{_first(r,'wins')} wins, {_first(r,'podiums')} podiums, best finish P{_first(r,'best_finish')}."),
        "Races strictly before the scored race's date.", empty_when=_no_starts),
    "driver_recent_form": Template(
        "facts.driver_recent_form",
        f"""
MATCH (d:Driver {{driverId: $driverId}})<-[:BY_DRIVER]-(res:Result)-[:FOR_RACE]->(ra:Race)
WHERE ra.date < date($before_date)
RETURN {DRIVER} AS driver, ra.year AS year, ra.name AS race, res.grid AS grid, res.positionText AS finish
ORDER BY ra.date DESC LIMIT 5
""",
        lambda r: (f"{r[0]['driver']}'s last {len(r)} races before this one: " +
                   "; ".join(f"{x['year']} {x['race']} P{x['finish']}" for x in r) + ".") if r else "",
        "Races strictly before the scored race's date."),
    "constructor_reliability": Template(
        "facts.constructor_reliability",
        f"""
MATCH (c:Constructor {{constructorId: $constructorId}})<-[:FOR_CONSTRUCTOR]-(res:Result)-[:FOR_RACE]->(ra:Race),
      (res)-[:HAS_STATUS]->(st:Status)
WHERE ra.date < date($before_date) AND ra.year >= $year_from AND NOT st.status IN $non_starts
RETURN c.constructor_name AS constructor, min(ra.year) AS from_year, count(res) AS starts,
       round(100.0 * sum(CASE WHEN res.position IS NOT NULL THEN 1 ELSE 0 END) / count(res), 1) AS finish_rate_pct,
       sum(CASE WHEN res.position <= 3 THEN 1 ELSE 0 END) AS podiums
""",
        lambda r: (f"{_first(r,'constructor')} since {_first(r,'from_year')} (before this race): {_first(r,'starts')} starts, "
                   f"{_first(r,'finish_rate_pct')}% classified finishes, {_first(r,'podiums')} podiums."),
        "Races strictly before the scored race's date, from two seasons earlier.",
        empty_when=lambda rows: not rows or not rows[0].get("starts")),
}

assert len(T) == 40, len(T)
