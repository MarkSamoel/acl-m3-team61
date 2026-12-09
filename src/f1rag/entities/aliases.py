"""
aliases.py - alias tables built from the SAME CSVs that Create_kg.py loads, so every ID
matches the knowledge graph exactly. No LLM, no guessing: one alias can map to several
IDs (e.g. "schumacher" -> Michael, Ralf, Mick), and the resolver decides what to do.

Data folder: $F1_DATA_DIR, else <project root>/data/raw  (CSV files are gitignored).
"""
from __future__ import annotations

import csv
import os
from collections import defaultdict
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from .normalize import norm, tokens

PROJECT_ROOT = Path(__file__).resolve().parents[3]
MISSING = {"\\N", ""}


def data_dir() -> Path:
    return Path(os.environ.get("F1_DATA_DIR", PROJECT_ROOT / "data" / "raw"))


def _read(name: str) -> list[dict]:
    with open(data_dir() / name, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


# ---------------------------------------------------------------------------
# Hand-written aliases (things the CSVs don't contain). Values are CSV refs, not IDs,
# so they stay readable and are checked against the data when the index is built.
# ---------------------------------------------------------------------------
CONSTRUCTOR_EXTRAS = {
    "redbull": "red_bull", "red bull racing": "red_bull", "rbr": "red_bull",
    "mercedes amg": "mercedes", "mercedes amg petronas": "mercedes", "merc": "mercedes",
    "amg": "mercedes", "scuderia ferrari": "ferrari", "alpha tauri": "alphatauri",
    "racing bulls": "rb", "visa cash app rb": "rb", "kick sauber": "sauber",
    "stake": "sauber", "alfa": "alfa", "aston": "aston_martin", "haas": "haas",
    "alpine": "alpine", "tororosso": "toro_rosso", "str": "toro_rosso",
}

CIRCUIT_EXTRAS = {
    "spa": "spa", "spa francorchamps": "spa", "interlagos": "interlagos",
    "sao paulo": "interlagos", "sakhir": "bahrain", "cota": "americas",
    "circuit of the americas": "americas", "austin": "americas", "barcelona": "catalunya",
    "catalunya": "catalunya", "montmelo": "catalunya", "abu dhabi": "yas_marina",
    "yas marina": "yas_marina", "singapore": "marina_bay", "marina bay": "marina_bay",
    "montreal": "villeneuve", "gilles villeneuve": "villeneuve", "mexico city": "rodriguez",
    "hermanos rodriguez": "rodriguez", "losail": "losail", "lusail": "losail",
    "jeddah": "jeddah", "baku": "baku", "zandvoort": "zandvoort", "spielberg": "red_bull_ring",
    "red bull ring": "red_bull_ring", "monaco": "monaco", "monte carlo": "monaco",
    "melbourne": "albert_park", "albert park": "albert_park", "imola": "imola",
    "suzuka": "suzuka", "hungaroring": "hungaroring", "budapest": "hungaroring",
    "silverstone": "silverstone", "monza": "monza", "las vegas": "vegas", "vegas": "vegas",
    "miami": "miami", "shanghai": "shanghai", "portimao": "portimao", "mugello": "mugello",
    "sochi": "sochi", "istanbul": "istanbul", "hockenheim": "hockenheimring",
    "nurburgring": "nurburgring", "paul ricard": "ricard", "sepang": "sepang",
}

# Nicknames / forenames that are unambiguous in modern usage (value = driverRef).
DRIVER_NICKNAMES = {
    "checo": "perez", "kimi": "raikkonen", "seb": "vettel", "lewis": "hamilton",
    "lando": "norris", "max": "max_verstappen", "charles": "leclerc", "nando": "alonso",
    "fernando alonso": "alonso", "oscar": "piastri", "valtteri": "bottas", "danny ric": "ricciardo",
    "schumi": "michael_schumacher", "hulk": "hulkenberg",
}

# Race-name adjectives users replace with a country/city ("Germany GP" -> German Grand Prix).
GP_SYNONYMS = {
    "germany": "german", "britain": "british", "great britain": "british", "uk": "british",
    "silverstone": "british", "england": "british", "italy": "italian", "monza": "italian",
    "spain": "spanish", "barcelona": "spanish", "france": "french", "japan": "japanese",
    "suzuka": "japanese", "brazil": "brazilian", "interlagos": "sao paulo",
    "belgium": "belgian", "spa": "belgian", "hungary": "hungarian", "austria": "austrian",
    "netherlands": "dutch", "holland": "dutch", "zandvoort": "dutch", "mexico": "mexico city",
    "usa": "united states", "us": "united states", "austin": "united states", "cota": "united states",
    "america": "united states", "china": "chinese", "canada": "canadian", "montreal": "canadian",
    "australia": "australian", "melbourne": "australian", "russia": "russian",
    "turkey": "turkish", "portugal": "portuguese", "malaysia": "malaysian", "korea": "korean",
    "india": "indian", "europe": "european", "saudi": "saudi arabian", "saudi arabia": "saudi arabian",
    "jeddah": "saudi arabian", "baku": "azerbaijan", "yas marina": "abu dhabi",
    "imola": "emilia romagna", "vegas": "las vegas", "lusail": "qatar", "losail": "qatar",
}

# Question words that are also entity names (a driver surnamed "Driver"): never an entity.
NEVER_ENTITY = {"driver", "drivers", "team", "race", "points", "pole", "grid", "season"}

# Common English words that are also driver surnames/codes: only match them when the user
# capitalised them ("Hill won" vs "uphill"), see extractor.
COMMON_WORDS = {
    "hill", "will", "may", "brown", "white", "green", "young", "king", "hunt", "moss", "rose",
    "rich", "best", "bell", "hall", "short", "long", "west", "north", "love", "rosa", "pace",
    "bird", "wood", "field", "black", "gray", "grey", "sharp", "cross", "brake", "speed", "max",
    "charles", "oscar", "lewis", "seb", "kimi", "per", "but", "all", "for", "and", "the", "who",
    "win", "won", "mas", "rai", "ver", "ham", "nor", "sai", "alo", "bot", "gas", "oco", "str",
    "rb", "alfa", "us", "amg",
}


@dataclass
class DriverInfo:
    driverId: int
    name: str
    surname: str
    ref: str
    code: str | None
    starts: int = 0
    seasons: set[int] = field(default_factory=set)


@dataclass
class Index:
    drivers: dict[int, DriverInfo]
    constructors: dict[int, str]               # id -> display name
    circuits: dict[int, str]                   # id -> circuit_name
    races: dict[int, dict]                     # raceId -> {name, year, date, circuitId}
    driver_alias: dict[tuple, set[int]]        # token tuple -> driverIds
    driver_codes: dict[str, set[int]]          # "HAM" -> {1}
    constructor_alias: dict[tuple, set[int]]
    circuit_alias: dict[tuple, set[int]]
    gp_alias: dict[tuple, str]                 # ("german",) -> "German Grand Prix"
    race_by_name_year: dict[tuple[str, int], int]
    constructor_seasons: dict[int, set[int]]
    circuit_years: dict[int, set[int]]
    max_ngram: int = 6

    def last_year(self, kind: str, ids) -> int:
        """Most recent season any candidate was active (used to break cross-type ties)."""
        if kind == "driver":
            return max((max(self.drivers[i].seasons, default=0) for i in ids), default=0)
        table = self.constructor_seasons if kind == "constructor" else self.circuit_years
        return max((max(table.get(i, ()), default=0) for i in ids), default=0)


def _key(text: str) -> tuple:
    return tuple(tokens(text))


def _clean_team(name: str) -> str:
    n = norm(name)
    for suffix in (" f1 team",):
        if n.endswith(suffix):
            n = n[: -len(suffix)]
    return n


@lru_cache(maxsize=1)
def build_index() -> Index:
    races = {}
    for r in _read("races.csv"):
        races[int(r["raceId"])] = {"name": r["name"], "year": int(r["year"]),
                                   "date": r["date"], "circuitId": int(r["circuitId"])}

    drivers: dict[int, DriverInfo] = {}
    for d in _read("drivers.csv"):
        did = int(d["driverId"])
        drivers[did] = DriverInfo(did, f'{d["forename"]} {d["surname"]}', d["surname"],
                                  d["driverRef"], None if d["code"] in MISSING else d["code"])

    constructor_seasons: dict[int, set[int]] = defaultdict(set)
    for res in _read("results.csv"):
        did, rid = int(res["driverId"]), int(res["raceId"])
        info = drivers[did]
        info.starts += 1
        info.seasons.add(races[rid]["year"])
        constructor_seasons[int(res["constructorId"])].add(races[rid]["year"])

    # ---- drivers
    driver_alias: dict[tuple, set[int]] = defaultdict(set)
    driver_codes: dict[str, set[int]] = defaultdict(set)
    ref_to_id = {}
    for info in drivers.values():
        ref_to_id[info.ref] = info.driverId
        driver_alias[_key(info.name)].add(info.driverId)
        driver_alias[_key(info.surname)].add(info.driverId)
        driver_alias[_key(info.ref.replace("_", " "))].add(info.driverId)
        if info.code:
            driver_codes[info.code.upper()].add(info.driverId)
    for alias, ref in DRIVER_NICKNAMES.items():
        driver_alias[_key(alias)] = {ref_to_id[ref]}       # explicit nickname wins

    # ---- constructors
    constructors, constructor_alias, cref = {}, defaultdict(set), {}
    for c in _read("constructors.csv"):
        cid = int(c["constructorId"])
        constructors[cid] = _display(c["name"])
        cref[c["constructorRef"]] = cid
        constructor_alias[tuple(_clean_team(c["name"]).split())].add(cid)
        constructor_alias[_key(c["constructorRef"].replace("_", " "))].add(cid)
    for alias, ref in CONSTRUCTOR_EXTRAS.items():
        constructor_alias[_key(alias)] = {cref[ref]}

    # ---- circuits (name, ref, city, country, extras). Country can map to several circuits.
    circuits, circuit_alias, ciref = {}, defaultdict(set), {}
    for c in _read("circuits.csv"):
        cid = int(c["circuitId"])
        circuits[cid] = _display(c["name"])
        ciref[c["circuitRef"]] = cid
        for text in (c["name"], c["circuitRef"].replace("_", " "), c["location"], c["country"]):
            if text in MISSING:
                continue
            # a circuit ref that is also a driver surname ("villeneuve", "rodriguez") would steal
            # the driver; skip it - the circuit's full name and city still match.
            if text == c["circuitRef"].replace("_", " ") and _key(text) in driver_alias \
                    and _key(text) not in {_key(c["location"]), _key(c["country"])}:
                continue
            circuit_alias[_key(text)].add(cid)
    for alias, ref in CIRCUIT_EXTRAS.items():
        circuit_alias[_key(alias)] = {ciref[ref]}

    # ---- races: "German Grand Prix" -> keys ("german",) and ("german","grand","prix")
    gp_alias, race_by_name_year = {}, {}
    for rid, r in races.items():
        race_by_name_year[(r["name"], r["year"])] = rid
        short = norm(r["name"]).replace(" grand prix", "").strip()
        gp_alias[tuple(short.split())] = r["name"]
    for syn, short in GP_SYNONYMS.items():
        if tuple(short.split()) in gp_alias:
            gp_alias.setdefault(_key(syn), gp_alias[tuple(short.split())])

    circuit_years: dict[int, set[int]] = defaultdict(set)
    for r in races.values():
        circuit_years[r["circuitId"]].add(r["year"])

    return Index(drivers, constructors, circuits, races, dict(driver_alias), dict(driver_codes),
                 dict(constructor_alias), dict(circuit_alias), gp_alias, race_by_name_year,
                 dict(constructor_seasons), dict(circuit_years))


def _display(name: str) -> str:
    import html
    n = html.unescape(name)
    return n[:-8] if n.endswith(" F1 Team") else n
