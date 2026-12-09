"""Interactive demo of Member 1: type F1 questions, including follow-ups.

    .\\run.bat try                 plain-English output
    .\\run.bat try --details       + scores, rule evidence and the embedding classifier's view
    .\\run.bat try --no-embed      never load the embedding model

Commands: 'reset' clears the conversation, empty line quits.
The conversation memory here is a small STAND-IN for Karim's session cache (Member 4),
so follow-ups such as "And in 2020?" can be tried now.
"""
import copy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from f1rag.contracts import Entities                                     # noqa: E402
from f1rag.understand import (DEPLOYED, check_required, classify_intent, extract_entities,  # noqa: E402
                              reply_to_clarification)

details = "--details" in sys.argv
use_embed = details and "--no-embed" not in sys.argv

INTENT_TEXT = {
    "driver_season_stats": "one driver in one season",
    "driver_circuit_record": "one driver at one circuit",
    "driver_career": "one driver's whole career",
    "constructor_performance": "a team's results",
    "teammate_h2h": "two drivers compared",
    "race_result": "the result of one race",
    "circuit_info": "facts about a circuit",
    "qualifying_grid": "pole / grid / qualifying",
    "pit_stops": "pit stops",
    "season_history": "a whole season (champion, drivers, team changes, races)",
    "podium_prediction": "a podium PREDICTION (goes to the prediction screen)",
}
METRIC_TEXT = {
    "points": "points", "wins": "number of wins", "podiums": "number of podiums",
    "avg_finish": "average finishing position", "starts": "number of starts",
    "poles": "number of poles", "first_last_win": "first and most recent win",
    "reliability": "reliability (how often they finished)", "finished_ahead": "who finished ahead more often",
    "outqualified": "who qualified ahead more often", "shared_races": "races together as teammates",
    "winner": "the winner", "podium": "the top three", "fastest_lap": "the fastest lap",
    "dnfs": "who did not finish", "location": "where it is", "races_held": "how many races it hosted",
    "first_last_year": "first and last year it was used", "most_wins": "who won there most",
    "pole": "who took pole", "grid_gain": "who gained most places from the grid",
    "q3_appearances": "number of Q3 appearances", "pole_count": "number of poles",
    "fastest_stop": "the fastest pit stop", "avg_stops": "average stops per driver",
    "driver_stops": "how many stops the driver made", "team_avg": "pit-stop speed per team",
    "points_leader": "the points leader / champion", "drivers_count": "how many drivers raced",
    "team_changes": "drivers who changed team", "races_count": "how many races there were",
}
if use_embed:
    try:
        from f1rag.intents.embed import classify_embedding
        classify_embedding("warm up")
    except Exception as exc:
        print(f"(embedding classifier unavailable: {exc.__class__.__name__}; rules only)")
        use_embed = False


def show_entities(e: Entities) -> str:
    parts = []
    if e.drivers: parts.append("drivers=" + ", ".join(f"{d.name}#{d.driverId}" for d in e.drivers))
    if e.constructor: parts.append(f"team={e.constructor.name}#{e.constructor.constructorId}")
    if e.circuit: parts.append(f"circuit={e.circuit.name}#{e.circuit.circuitId}")
    if e.race: parts.append(f"race={e.race.year} {e.race.name}#{e.race.raceId}")
    if e.season: parts.append(f"season={e.season}")
    if e.year_from or e.year_to: parts.append(f"range={e.year_from}-{e.year_to}")
    if e.before_year: parts.append(f"before={e.before_year}")
    if e.grid: parts.append(f"grid=P{e.grid}")
    if e.qualifying_position: parts.append(f"quali=P{e.qualifying_position}")
    return "; ".join(parts) or "(none)"


intent = metric = None
cache = Entities()
pending = None          # (clarification, intent, metric, entities) waiting for the user's answer


def merge(cache_, new):
    """Stand-in for Karim's session merge: replace only the slots the new message names."""
    merged = copy.deepcopy(cache_)
    if new.drivers: merged.drivers = new.drivers
    for s_ in ("constructor", "circuit", "race", "before_year", "grid", "qualifying_position"):
        if getattr(new, s_) is not None: setattr(merged, s_, getattr(new, s_))
    if new.year_from or new.year_to:
        merged.year_from, merged.year_to, merged.season = new.year_from, new.year_to, None
    elif new.season is not None:
        merged.season, merged.year_from, merged.year_to = new.season, None, None
        if new.race is None: merged.race = None
    return merged


def apply_choice(clar, choice, ent):
    from f1rag.contracts import CircuitRef, ConstructorRef, DriverRef, RaceRef
    from f1rag.entities.aliases import build_index
    idx = build_index()
    if isinstance(choice, DriverRef):
        if clar.slot == "driver2": ent.drivers = ent.drivers[:1] + [choice]
        else: ent.drivers = [choice] + ent.drivers[1:]
    elif isinstance(choice, ConstructorRef): ent.constructor = choice
    elif isinstance(choice, CircuitRef): ent.circuit = choice
    elif isinstance(choice, int) and clar.slot == "race":
        name = next((r["name"] for r in idx.races.values() if r["name"] in clar.question), None)
        rid = idx.race_by_name_year.get((name, choice))
        if rid:
            r = idx.races[rid]; ent.race = RaceRef(rid, r["name"], r["year"], r["date"])
            ent.season = choice
    elif isinstance(choice, int):
        ent.season = choice
    return ent


print(f"Ask an F1 question. 'reset' = new conversation, empty line = quit."
      f"{'' if details else '  (run with --details to see scores and reasons)'}")
while True:
    q = input("\n> ").strip()
    if not q:
        break
    if q.lower() == "reset":
        intent = metric = None; cache = Entities(); print("  (conversation cleared)"); continue

    # ---- 0. is this the answer to a question we asked?
    if pending:
        clar, p_intent, p_metric, p_ent = pending
        choice = reply_to_clarification(q, clar)
        if choice is not None:
            pending = None
            ent = apply_choice(clar, choice, p_ent)
            merged = merge(cache, ent)
            missing = check_required(p_intent, p_metric, merged)
            intent, metric, cache = p_intent, p_metric, merged
            print(f"  UNDERSTOOD : your answer to my question -> {getattr(choice, 'name', choice)}")
            print("  FOUND      :", show_entities(merged))
            print("  REPLY      : \"" + missing.question + "\"" if missing else
                  f"  NEXT       : ready - the graph query '{intent}.{metric or ''}' would run (Member 2)")
            print("  MEMORY     :", intent, "|", show_entities(cache))
            continue
        pending = None          # not an answer -> treat it as a new message

    d = classify_intent(q, intent, metric)
    res = extract_entities(q, context=cache, followup=d.intent.is_followup)

    # ---- 1. what kind of question
    if d.intent.label == "out_of_scope":
        print("  UNDERSTOOD : not something the F1 results graph can answer")
        print("  REPLY      : \"I don't have the knowledge to answer that.\"  (memory kept)")
    elif d.intent.needs_rephrase:
        print("  UNDERSTOOD : not sure what kind of question this is")
        print("  REPLY      : \"Could you rephrase that?\"")
    else:
        what = INTENT_TEXT.get(d.intent.label, d.intent.label)
        asks = METRIC_TEXT.get(d.metric or "", "")
        fu = "  (follow-up: same question type as before)" if d.intent.is_followup else ""
        print(f"  UNDERSTOOD : a question about {what}{' -> ' + asks if asks else ''}{fu}")

    # ---- 2. names found + notes
    for n in res.notes:
        print("  NOTE       :", n)
    if d.intent.label not in ("out_of_scope", None) and not d.intent.needs_rephrase:
        if res.clarification:
            print("  REPLY      : \"" + res.clarification.question + "\"")
            pending = (res.clarification, d.intent.label, d.metric, res.entities)
        else:
            merged = merge(cache, res.entities)
            missing = check_required(d.intent.label, d.metric, merged)
            intent, metric, cache = d.intent.label, d.metric, merged
            print("  FOUND      :", show_entities(merged))
            if missing:
                print("  REPLY      : \"" + missing.question + "\"")
            else:
                print(f"  NEXT       : ready - the graph query '{intent}.{metric or ''}' would run (Member 2)")

    # ---- 3. details for the report / debugging
    if details:
        print(f"  [details] intent={d.intent.label} metric={d.metric} method={d.intent.method} "
              f"score={d.intent.score:.2f} second={d.intent.second_label}:{d.intent.second_score:.2f}")
        print("  [details] why:", "; ".join(d.evidence))
        if use_embed and d.intent.method != "embedding":
            e = classify_embedding(q)
            print(f"  [details] embedding view: {e.label or 'REPHRASE'} ({e.reason}); nearest example: {e.nearest_example!r}")
    print("  MEMORY     :", (intent or "-"), "|", show_entities(cache))
