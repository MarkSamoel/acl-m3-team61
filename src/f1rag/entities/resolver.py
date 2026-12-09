"""
resolver.py - Phase 4: turn Mentions into Entities, or ask (Clarification). Never guess.

Order for an ambiguous name ("Schumacher" -> Michael, Ralf, Mick):
  1. TIME CONTEXT: keep only candidates active in the question's season / race year / range
     (or in the cached season for a follow-up). One left -> resolved, with a note.
  2. DOMINANCE: one candidate has >= 10x the race starts of every other ("Hamilton": Lewis 356
     vs Duncan 5) -> resolved, with a note shown in the trace. Schumacher, Verstappen, Rosberg,
     Senna, Hill... are NOT dominant -> ask.
  3. Otherwise -> Clarification listing the candidates with their seasons.
Typos ("Hamiltn") are matched with rapidfuzz: >= FUZZY_ACCEPT -> accepted with a note;
FUZZY_ASK..FUZZY_ACCEPT -> "Did you mean ...?" clarification; lower -> ignored.
Missing required slots are checked by check_required() AFTER the session cache is merged.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from rapidfuzz import fuzz, process

from f1rag.contracts import (CircuitRef, Clarification, ConstructorRef, DriverRef, Entities,
                             RaceRef)
from f1rag.intents.labels import REQUIRED_SLOTS

from .aliases import COMMON_WORDS, build_index
from .extractor import Mention, Mentions, extract_mentions
from .normalize import raw_tokens, tokens

DOMINANCE_RATIO = 10
FUZZY_ACCEPT = 88
FUZZY_ASK = 75
FUZZY_ASK_IN_SEASON = 65   # lower bar when candidates are limited to the question's season(s)

# Capitalised words that are normal question words, not names (so they are never fuzzed).
NOT_NAMES = {
    "who", "what", "which", "when", "where", "how", "did", "does", "do", "was", "were", "is",
    "are", "has", "have", "had", "can", "could", "will", "would", "should", "give", "tell",
    "show", "list", "predict", "compare", "between", "and", "or", "the", "a", "an", "in", "at",
    "on", "of", "for", "from", "to", "grand", "prix", "gp", "f1", "formula", "q1", "q2", "q3",
    "p1", "p2", "p3", "dnf", "fia", "world", "championship", "champion", "season", "team",
    "driver", "race", "circuit", "track", "pole", "podium", "i", "me", "my", "please", "thanks",
    "hi", "hello", "ok", "okay", "yes", "no", "also", "then", "same", "about", "his", "he",
    "first", "last", "best", "most", "top", "total", "career", "average", "fastest",
}


@dataclass
class Resolution:
    entities: Entities
    clarification: Clarification | None = None
    notes: list[str] = field(default_factory=list)      # shown in the retrieval trace


# ---------------------------------------------------------------------------- helpers
def _active(idx, kind: str, i: int) -> set[int]:
    if kind == "driver":
        return idx.drivers[i].seasons
    return (idx.constructor_seasons if kind == "constructor" else idx.circuit_years).get(i, set())


def _driver_label(idx, did: int) -> str:
    d = idx.drivers[did]
    yrs = f"{min(d.seasons)}-{max(d.seasons)}" if d.seasons else "no starts"
    return f"{d.name} ({yrs})"


def _active_years(m: Mentions, context: Entities | None) -> set[int]:
    """Seasons the question is about: race year, season, range, else the cached ones."""
    years: set[int] = set()
    if m.races and m.races[0].year:
        years.add(m.races[0].year)
    if m.season:
        years.add(m.season)
    if m.year_from or m.year_to:
        years |= set(range(m.year_from or 1950, (m.year_to or 2024) + 1))
    if not years and context is not None:
        if context.race:
            years.add(context.race.year)
        if context.season:
            years.add(context.season)
        if context.year_from or context.year_to:
            years |= set(range(context.year_from or 1950, (context.year_to or 2024) + 1))
    return years


def resolve_driver(mention: Mention, years: set[int]) -> tuple[list[int], str | None]:
    """-> (ids, note). One id = resolved."""
    idx = build_index()
    ids = list(mention.ids)
    if len(ids) == 1:
        return ids, None
    if years:
        active = [i for i in ids if idx.drivers[i].seasons & years]
        if len(active) == 1:
            return active, (f"'{mention.text}' matched {len(ids)} drivers; only "
                            f"{idx.drivers[active[0]].name} raced in {min(years)}"
                            f"{'' if len(years) == 1 else '-' + str(max(years))}")
        if active:
            ids = active
    ranked = sorted(ids, key=lambda i: -idx.drivers[i].starts)
    top, rest = ranked[0], ranked[1:]
    if all(idx.drivers[top].starts >= DOMINANCE_RATIO * max(idx.drivers[r].starts, 1) for r in rest):
        others = ", ".join(_driver_label(idx, r) for r in rest)
        return [top], (f"'{mention.text}' also matches {others}; assumed "
                       f"{idx.drivers[top].name} ({idx.drivers[top].starts} starts, "
                       f">= {DOMINANCE_RATIO}x the others)")
    return ranked, None


def _fuzzy_names(message: str, m: Mentions, years: set[int]) -> tuple[list[Mention], Clarification | None, list[str]]:
    """Capitalised words that matched nothing -> close driver/team/circuit names.
    With a season in the question only entities active then are candidates ("Leklerk" in 2022
    -> Leclerc, not the 1960s driver de Klerk)."""
    idx = build_index()
    matched = set()
    for group in (m.drivers, m.constructors, m.circuits):
        for mention in group:
            matched |= set(mention.text.split())
    for r in m.races:
        matched |= set(r.text.split())
    choices = {}
    for table, kind in ((idx.driver_alias, "driver"), (idx.constructor_alias, "constructor"),
                        (idx.circuit_alias, "circuit")):
        for key, ids in table.items():
            if len(key) == 1 and len(key[0]) >= 4 and key[0] not in COMMON_WORDS:
                if years:
                    ids = {i for i in ids if _active(idx, kind, i) & years}
                    if not ids:
                        continue
                choices.setdefault(key[0], (kind, ids))
    ask_bar = FUZZY_ASK_IN_SEASON if years else FUZZY_ASK
    found, notes = [], []
    for orig, tok in zip(raw_tokens(message), tokens(message)):
        if not orig[:1].isupper() or tok in matched or tok in NOT_NAMES or tok.isdigit() or len(tok) < 4:
            continue
        best = process.extractOne(tok, choices.keys(), scorer=fuzz.ratio)
        if not best:
            continue
        name, score, _ = best
        kind, ids = choices[name]
        if score >= FUZZY_ACCEPT:
            found.append(Mention(name, kind, sorted(ids), "fuzzy"))
            notes.append(f"'{orig}' read as '{name}' (typo match {score:.0f}%)")
        elif score >= ask_bar:
            label = name.title()
            if kind == "driver" and len(ids) == 1:
                label = idx.drivers[next(iter(ids))].name
            return found, Clarification(kind, f"Did you mean {label}?", sorted(ids)), notes
    return found, None, notes


# ---------------------------------------------------------------------------- main API
def resolve(message: str, m: Mentions | None = None, context: Entities | None = None) -> Resolution:
    """Mentions -> Entities (unambiguous slots only) or a Clarification. `context` = the session
    cache (Karim), used ONLY to disambiguate (e.g. cached season), never to fill slots here."""
    idx = build_index()
    m = m or extract_mentions(message)
    ent, notes = Entities(), []

    years = _active_years(m, context)
    fuzzy, ask, fnotes = _fuzzy_names(message, m, years)
    notes += fnotes
    for f in fuzzy:
        getattr(m, f.kind + "s").append(f)
    if ask:
        return Resolution(ent, ask, notes)

    # drivers (max 2)
    for k, mention in enumerate(m.drivers[:2]):
        ids, note = resolve_driver(mention, years)
        if note:
            notes.append(note)
        if len(ids) > 1:
            opts = [DriverRef(i, idx.drivers[i].name) for i in ids]
            q = ("Which " + mention.text.title() + " do you mean: "
                 + ", ".join(_driver_label(idx, i) for i in ids[:-1])
                 + " or " + _driver_label(idx, ids[-1]) + "?")
            return Resolution(ent, Clarification("driver2" if k else "driver", q, opts), notes)
        ent.drivers.append(DriverRef(ids[0], idx.drivers[ids[0]].name))

    # constructor
    if m.constructors:
        ids = m.constructors[0].ids
        if len(ids) > 1 and years:
            ids = [i for i in ids if idx.constructor_seasons.get(i, set()) & years] or ids
        if len(ids) > 1:
            opts = [ConstructorRef(i, idx.constructors[i]) for i in ids]
            return Resolution(ent, Clarification("constructor", "Which team do you mean: "
                              + ", ".join(o.name for o in opts) + "?", opts), notes)
        ent.constructor = ConstructorRef(ids[0], idx.constructors[ids[0]])

    # circuit (a country can name several circuits: "Italy")
    if m.circuits:
        ids = m.circuits[0].ids
        if len(ids) > 1 and years:
            ids = [i for i in ids if idx.circuit_years.get(i, set()) & years] or ids
        if len(ids) > 1:
            opts = [CircuitRef(i, idx.circuits[i]) for i in ids]
            return Resolution(ent, Clarification("circuit", "Which circuit do you mean: "
                              + ", ".join(o.name for o in opts) + "?", opts), notes)
        ent.circuit = CircuitRef(ids[0], idx.circuits[ids[0]])

    # race
    if m.races:
        r = m.races[0]
        if len(r.raceIds) == 1:
            info = idx.races[r.raceIds[0]]
            ent.race = RaceRef(r.raceIds[0], info["name"], info["year"], info["date"])
        elif not r.raceIds:
            held = sorted(idx.races[i]["year"] for (n, _), i in idx.race_by_name_year.items()
                          if n == r.race_name)
            return Resolution(ent, Clarification(
                "race", f"There was no {r.race_name} in {r.year} in the data "
                f"(it was held {held[0]}-{held[-1]}, not every year). Which year do you mean?",
                held[-5:]), notes)
        elif context is not None and context.season and \
                (rid := idx.race_by_name_year.get((r.race_name, context.season))):
            info = idx.races[rid]
            ent.race = RaceRef(rid, info["name"], info["year"], info["date"])
            notes.append(f"race year taken from the cached season {context.season}")
        else:
            years_held = sorted(idx.races[i]["year"] for i in r.raceIds)
            return Resolution(ent, Clarification(
                "race", f"Which year's {r.race_name}? (held {years_held[0]}-{years_held[-1]}; "
                f"most recent {years_held[-1]})", years_held[-5:]), notes)

    ent.season, ent.year_from, ent.year_to = m.season, m.year_from, m.year_to
    ent.before_year, ent.grid, ent.qualifying_position = m.before_year, m.grid, m.qualifying_position
    return Resolution(ent, None, notes)


SLOT_QUESTIONS = {
    "driver": "Which driver do you mean?",
    "driver2": "Which second driver should I compare with?",
    "constructor": "Which team do you mean?",
    "circuit": "Which circuit do you mean?",
    "race": "Which race do you mean? Give the Grand Prix and the year, e.g. 'the 2021 Italian GP'.",
    "season": "Which season?",
    "year_range": "Which seasons? For example 'between 2014 and 2021'.",
}


def _has(slot: str, e: Entities) -> bool:
    return {
        "driver": len(e.drivers) >= 1, "driver2": len(e.drivers) >= 2,
        "constructor": e.constructor is not None, "circuit": e.circuit is not None,
        "race": e.race is not None, "season": e.season is not None,
        "year_range": bool(e.year_from or e.year_to),
    }[slot]


def check_required(intent: str, metric: str | None, e: Entities) -> Clarification | None:
    """Run AFTER the session cache has been merged. Missing slot -> ask (never guess)."""
    # small derivations that are not guesses
    if intent == "season_history" and metric == "team_changes" and e.season and not (e.year_from or e.year_to):
        e.year_from, e.year_to = e.season - 1, e.season          # "changed teams in 2021" = 2020->2021
    needs_race = any("race" in (s if isinstance(s, tuple) else (s,))
                     for s in REQUIRED_SLOTS.get((intent, metric or ""), []))
    if needs_race and e.race is None and e.circuit and e.season:
        idx = build_index()
        rid = next((i for i, r in idx.races.items()
                    if r["circuitId"] == e.circuit.circuitId and r["year"] == e.season), None)
        if rid:                                         # "Monza in 2021" / "Qatar 2023" -> that race
            r = idx.races[rid]
            e.race = RaceRef(rid, r["name"], r["year"], r["date"])
    if intent == "podium_prediction":
        key = ("podium_prediction", "")
    else:
        key = (intent, metric or "")
    for slot in REQUIRED_SLOTS.get(key, []):
        options = slot if isinstance(slot, tuple) else (slot,)
        if not any(_has(s, e) for s in options):
            return Clarification(options[0], SLOT_QUESTIONS[options[0]])
    return None


# ---------------------------------------------------------------------------- clarification replies
_ORDINALS = {"first": 0, "1st": 0, "one": 0, "second": 1, "2nd": 1, "two": 1, "third": 2,
             "3rd": 2, "three": 2, "fourth": 3, "4th": 3, "last": -1, "latter": -1, "former": 0}


def answer_clarification(reply: str, clarification: Clarification):
    """The user's reply to a clarifying question -> the chosen option, or None (ask again).
    Accepts a name ("Michael", "Mick Schumacher", "Jos"), a year ("2019"), an ordinal
    ("the first one", "the last") or a number ("2"). Karim's session stores the pending
    Clarification and calls this with the next message."""
    opts = list(clarification.options or [])
    if not opts:
        return None
    text = " ".join(tokens(reply))
    words = text.split()
    # 1) years (race-year questions)
    if all(isinstance(o, int) and o > 1900 for o in opts):
        for w in words:
            if w.isdigit() and int(w) in opts or (w.isdigit() and len(w) == 4):
                return int(w)
    # 2) a name: compare reply words with the words that DISTINGUISH each option
    #    (Michael / Ralf / Mick - not the shared "Schumacher"), typo-tolerant.
    def name_words(o):
        return tokens(getattr(o, "name", None) or str(o))
    all_words = [set(name_words(o)) for o in opts]
    scored = []
    for k, o in enumerate(opts):
        unique = [w for w in all_words[k] if sum(w in ws for ws in all_words) == 1 and len(w) > 2]
        if text == " ".join(name_words(o)):
            best = 100.0
        else:
            best = max((fuzz.ratio(w, u) for w in words for u in unique), default=0.0)
        scored.append((best, o))
    scored.sort(key=lambda t: -t[0])
    if scored[0][0] >= 80 and (len(scored) == 1 or scored[0][0] - scored[1][0] >= 10):
        return scored[0][1]
    # 3) ordinals / numbers
    for w in words:
        if w in _ORDINALS:
            return opts[_ORDINALS[w]] if abs(_ORDINALS[w]) <= len(opts) else None
        if w.isdigit() and 1 <= int(w) <= len(opts):
            return opts[int(w) - 1]
    return None
