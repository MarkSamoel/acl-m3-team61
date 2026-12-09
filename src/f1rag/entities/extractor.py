"""
extractor.py - Phase 1: find entity MENTIONS in a message and map them to graph IDs.

extract_mentions(msg) -> Mentions   (every candidate ID kept; nothing guessed)
to_entities(mentions) -> (Entities, ambiguities)   (fills only slots with exactly one ID)

Ambiguous or missing slots are turned into Clarifications by resolver.py (Phase 4).
User text never leaves this module except as integer IDs / years, so it can never be
concatenated into Cypher.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from f1rag.contracts import CircuitRef, ConstructorRef, DriverRef, Entities, RaceRef

from .aliases import COMMON_WORDS, NEVER_ENTITY, build_index
from .normalize import raw_tokens, strip_accents, tokens

YEAR = r"(19[5-9]\d|20\d\d)"
MONTHS = {"january", "february", "march", "april", "june", "july", "august",
          "september", "october", "november", "december"}
PRONOUNS_DRIVER = {"he", "his", "him", "himself"}

RANGE_PATTERNS = [
    re.compile(rf"\bbetween\s+{YEAR}\s+and\s+{YEAR}\b"),
    re.compile(rf"\bfrom\s+{YEAR}\s+(?:to|until|till|through|thru)\s+{YEAR}\b"),
    re.compile(rf"\b{YEAR}\s*(?:-|–|—|to|/)\s*{YEAR}\b"),
]
BEFORE = re.compile(rf"\b(?:before|prior to|pre)\s+{YEAR}\b")
UNTIL = re.compile(rf"\b(?:until|till|up to|through)\s+{YEAR}\b")
SINCE = re.compile(rf"\b(?:since|from)\s+{YEAR}\b")
AFTER = re.compile(rf"\bafter\s+{YEAR}\b")
ANY_YEAR = re.compile(rf"\b{YEAR}\b")

ORDINAL_WORDS = {w: i for i, w in enumerate(
    "first second third fourth fifth sixth seventh eighth ninth tenth eleventh twelfth thirteenth "
    "fourteenth fifteenth sixteenth seventeenth eighteenth nineteenth twentieth".split(), start=1)}
ORD = r"(\d{1,2}|" + "|".join(ORDINAL_WORDS) + r")(?:st|nd|rd|th)?"
DRIVER_CUES = re.compile(r"\b(he|his|him|career|drove|driver|raced|himself|teammate)\b")
TEAM_CUES = re.compile(r"\b(team|constructor|they|their|them|car|cars|reliab\w*|manufacturer)\b")


def _ord(value: str) -> int:
    return int(value) if value.isdigit() else ORDINAL_WORDS[value]
GRID_PATTERNS = [
    re.compile(rf"\bstart(?:s|ing|ed)?\s+(?:from\s+|in\s+|at\s+|on\s+)?(?:p|position\s+)?{ORD}\b"),
    re.compile(rf"\bgrid(?:\s+position|\s+slot)?\s+(?:of\s+|is\s+|=\s*)?(?:p)?{ORD}\b"),
    re.compile(rf"\bp{ORD}\s+on\s+the\s+grid\b"),
]
QUALI_PATTERNS = [
    re.compile(rf"\bqualif(?:ied|ies|ying|y)\s+(?:in\s+|at\s+|as\s+|position\s+)?(?:p)?{ORD}\b"),
    re.compile(rf"\bq(?:uali)?\s*(?:position|pos)\s+(?:p)?{ORD}\b"),
]
POLE = re.compile(r"\b(?:from|on)\s+(?:the\s+)?pole\b")


@dataclass
class Mention:
    text: str            # what the user wrote (normalised)
    kind: str            # "driver" | "constructor" | "circuit"
    ids: list[int]       # 1 id = resolved; >1 = ambiguous
    how: str             # "alias" | "code" | "nickname"
    also: list[str] = field(default_factory=list)   # other entity types this text matched


@dataclass
class RaceMention:
    text: str
    race_name: str       # "German Grand Prix"
    year: int | None
    raceIds: list[int]   # 1 = resolved; >1 = year missing; 0 = no such race that year


@dataclass
class Mentions:
    drivers: list[Mention] = field(default_factory=list)
    constructors: list[Mention] = field(default_factory=list)
    circuits: list[Mention] = field(default_factory=list)
    races: list[RaceMention] = field(default_factory=list)
    season: int | None = None
    year_from: int | None = None
    year_to: int | None = None
    before_year: int | None = None
    years: list[int] = field(default_factory=list)       # every year seen
    grid: int | None = None
    qualifying_position: int | None = None
    pronoun_driver: bool = False                          # "he", "his" -> reuse cached driver

    @property
    def has_f1_entity(self) -> bool:
        return bool(self.drivers or self.constructors or self.circuits or self.races)

    @property
    def named_slots(self) -> set[str]:
        s = set()
        if self.drivers: s.add("driver")
        if len(self.drivers) > 1: s.add("driver2")
        if self.constructors: s.add("constructor")
        if self.circuits: s.add("circuit")
        if self.races: s.add("race")
        if self.season is not None: s.add("season")
        if self.year_from or self.year_to: s.add("year_range")
        if self.before_year: s.add("before_year")
        return s


# ---------------------------------------------------------------------------
def extract_mentions(message: str) -> Mentions:
    idx = build_index()
    m = Mentions()
    low = strip_accents(message).lower()

    # 1) years and ranges (on the raw lowercase text so "2014-2021" survives)
    used_years: set[int] = set()
    for pat in RANGE_PATTERNS:
        hit = pat.search(low)
        if hit:
            a, b = sorted((int(hit.group(1)), int(hit.group(2))))
            m.year_from, m.year_to = a, b
            used_years |= {a, b}
            break
    if (hit := BEFORE.search(low)):
        m.before_year = int(hit.group(1)); used_years.add(m.before_year)
    if m.year_to is None and (hit := UNTIL.search(low)):
        m.year_to = int(hit.group(1)); used_years.add(m.year_to)
    if m.year_from is None and (hit := SINCE.search(low)):
        m.year_from = int(hit.group(1)); used_years.add(m.year_from)
    if m.year_from is None and (hit := AFTER.search(low)):
        m.year_from = int(hit.group(1)) + 1; used_years.add(int(hit.group(1)))
    m.years = [int(y) for y in ANY_YEAR.findall(low)]
    free_years = [y for y in m.years if y not in used_years]
    if len(set(free_years)) == 1:
        m.season = free_years[0]

    # 2) prediction inputs
    for pat in GRID_PATTERNS:
        if (hit := pat.search(low)) and 1 <= _ord(hit.group(1)) <= 30:
            m.grid = _ord(hit.group(1)); break
    for pat in QUALI_PATTERNS:
        if (hit := pat.search(low)) and 1 <= _ord(hit.group(1)) <= 30:
            m.qualifying_position = _ord(hit.group(1)); break
    if POLE.search(low):
        if "qualif" in low and m.qualifying_position is None:
            m.qualifying_position = 1
        elif m.grid is None:
            m.grid = 1

    # 3) tokens; digits are never entity tokens
    norm_toks = tokens(message)
    orig_toks = raw_tokens(message)
    used = [t.isdigit() for t in norm_toks]
    m.pronoun_driver = any(t in PRONOUNS_DRIVER for t in norm_toks)

    # 4) races: "<gp alias> grand prix|gp" (+ a year next to it, or the only season)
    i = 0
    while i < len(norm_toks):
        end = None
        if norm_toks[i] == "gp":
            end = i + 1
        elif norm_toks[i] == "grand" and i + 1 < len(norm_toks) and norm_toks[i + 1] == "prix":
            end = i + 2
        if end is not None:
            for n in (3, 2, 1):
                key = tuple(norm_toks[max(0, i - n):i])
                if len(key) == n and key in idx.gp_alias and not any(used[i - n:i]):
                    _add_race(m, idx, key, norm_toks, i - n, end, used)
                    break
            i = end
        else:
            i += 1

    # 5) driver codes ("HAM", "VER") - only when written in capitals
    for j, tok in enumerate(orig_toks):
        if not used[j] and len(tok) == 3 and tok.isupper() and tok in idx.driver_codes:
            ids = sorted(idx.driver_codes[tok])
            m.drivers.append(Mention(tok.lower(), "driver", ids, "code"))
            used[j] = True

    # 6) longest-first n-gram scan for constructors, circuits, drivers
    i = 0
    while i < len(norm_toks):
        matched = False
        for n in range(min(idx.max_ngram, len(norm_toks) - i), 0, -1):
            if any(used[i:i + n]):
                continue
            key = tuple(norm_toks[i:i + n])
            if n == 1 and not _single_token_ok(key[0], orig_toks[i]):
                continue
            hits = [(kind, table[key]) for kind, table in (
                ("constructor", idx.constructor_alias),
                ("circuit", idx.circuit_alias),
                ("driver", idx.driver_alias)) if key in table]
            if not hits:
                continue
            # priority: a multi-word driver full name beats everything. When the same text names
            # entities of different types ("Prost" = driver + team, "Hill" = 3 drivers + a team):
            # 1) context words decide ("his career" -> driver, "their car" -> team);
            # 2) otherwise the reading active most recently wins. Others are kept in `also`.
            full_name = next(((k, v) for k, v in hits if k == "driver" and n >= 2), None)
            kinds = {k for k, _ in hits}
            cue = None
            if {"driver", "constructor"} <= kinds:
                d_cue, t_cue = bool(DRIVER_CUES.search(low)), bool(TEAM_CUES.search(low))
                cue = "driver" if d_cue and not t_cue else "constructor" if t_cue and not d_cue else None
            kind, ids = full_name or next(((k, v) for k, v in hits if k == cue), None) or \
                max(hits, key=lambda h: idx.last_year(h[0], h[1]))
            mention = Mention(" ".join(key), kind, sorted(ids), "alias",
                              also=[k for k, _ in hits if k != kind])
            getattr(m, kind + "s").append(mention)
            for k in range(i, i + n):
                used[k] = True
            i += n
            matched = True
            break
        if not matched:
            i += 1

    _dedupe(m)
    return m


def _single_token_ok(tok: str, orig: str) -> bool:
    if tok in MONTHS or tok in NEVER_ENTITY or len(tok) < 2:
        return False
    if tok in COMMON_WORDS:
        return orig[:1].isupper()          # "Hill" yes, "hill" no; "Max" yes, "max points" no
    return True


def _add_race(m: Mentions, idx, key, toks, start, end, used) -> None:
    race_name = idx.gp_alias[key]
    year = None
    if start - 1 >= 0 and toks[start - 1].isdigit() and len(toks[start - 1]) == 4:
        year = int(toks[start - 1])                       # "2019 German GP"
    elif end < len(toks) and toks[end].isdigit() and len(toks[end]) == 4:
        year = int(toks[end])                             # "German GP 2019"
    elif m.season is not None:
        year = m.season                                   # "German GP in 2019"
    if year is not None:
        rid = idx.race_by_name_year.get((race_name, year))
        ids = [rid] if rid else []
    else:
        ids = sorted(r for (n, _), r in idx.race_by_name_year.items() if n == race_name)
    m.races.append(RaceMention(" ".join(toks[start:end]), race_name, year, ids))
    for k in range(start, end):
        used[k] = True


def _dedupe(m: Mentions) -> None:
    for kind in ("drivers", "constructors", "circuits"):
        seen, out = set(), []
        for mention in getattr(m, kind):
            key = tuple(mention.ids)
            if key not in seen:
                seen.add(key); out.append(mention)
        setattr(m, kind, out)


# ---------------------------------------------------------------------------
def to_entities(m: Mentions) -> tuple[Entities, dict[str, list[int]]]:
    """Fill only slots with exactly one candidate. Returns (entities, ambiguous_slots)."""
    idx = build_index()
    ent, ambiguous = Entities(), {}
    for k, mention in enumerate(m.drivers[:2]):
        if len(mention.ids) == 1:
            d = idx.drivers[mention.ids[0]]
            ent.drivers.append(DriverRef(d.driverId, d.name))
        else:
            ambiguous[f"driver{k + 1}" if k else "driver"] = mention.ids
    if m.constructors:
        c = m.constructors[0]
        if len(c.ids) == 1:
            ent.constructor = ConstructorRef(c.ids[0], idx.constructors[c.ids[0]])
        else:
            ambiguous["constructor"] = c.ids
    if m.circuits:
        c = m.circuits[0]
        if len(c.ids) == 1:
            ent.circuit = CircuitRef(c.ids[0], idx.circuits[c.ids[0]])
        else:
            ambiguous["circuit"] = c.ids
    if m.races:
        r = m.races[0]
        if len(r.raceIds) == 1:
            info = idx.races[r.raceIds[0]]
            ent.race = RaceRef(r.raceIds[0], info["name"], info["year"], info["date"])
        else:
            ambiguous["race"] = r.raceIds
    ent.season, ent.year_from, ent.year_to = m.season, m.year_from, m.year_to
    ent.before_year, ent.grid, ent.qualifying_position = m.before_year, m.grid, m.qualifying_position
    return ent, ambiguous
