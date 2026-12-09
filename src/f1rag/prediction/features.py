"""
features.py - pre-race features for the Milestone 1 podium model, computed from the M1 CSVs.

The brief: features the graph does not hold (standings, form) are computed "from the Milestone 1
CSVs with the same leakage rules as Milestone 1", and the M2 graph is NOT extended for them.
This file is a line-by-line port of the M1 notebook (Kaggle v13), cells 43-62 and 97-102:

  cleaning   results deduplicated to one row per (raceId, driverId) (prefer grid > 0, then lowest
             resultId); Q1 times parsed to seconds; the verified Suzuka anomaly (race 255,
             driver 87, Q1 > 300 s) becomes missing.
  features   grid, grid_missing | qualifying_position, q1_seconds, qualifying_available, q1_missing
             | driver_prior_starts, driver_career_podium_rate, driver_last5_podium_rate
             | constructor_prior_entries, constructor_career_podium_rate, constructor_last5_podium_rate
             (constructor form aggregated at constructor-race grain first, then shifted)
             | driver_points_before_race, constructor_points_before_race (same season, earlier races)
             | year, round
  leakage    every history feature uses races STRICTLY BEFORE the scored race; the current race's
             finish, points and status are never inputs.

Two cases:
  * the driver actually entered that race -> the row of the M1 modelling table (exactly M1's values);
  * the driver did not enter it (a "what if") -> the same formulas over strictly earlier races,
    with the constructor taken from the user or the driver's latest earlier team.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import pandas as pd

from f1rag.config import data_dir
from f1rag.contracts import FEATURE_COLUMNS, DriverRef, FeatureRow, RaceRef

TRAIN_YEARS = (2006, 2019)          # M1 chronological split: train 2006-2019, val 2020-21, test 2022-24
DERIVED = ("grid_missing", "qualifying_available", "q1_missing")   # computed from their inputs


# ----------------------------------------------------------------------------- loading + cleaning
def _read(name: str) -> pd.DataFrame:
    return pd.read_csv(data_dir() / f"{name}.csv", na_values=[r"\N"])


def _lap_time_to_seconds(value) -> float:
    if pd.isna(value):
        return np.nan
    try:
        minutes, seconds = str(value).split(":")
        return int(minutes) * 60 + float(seconds)
    except (ValueError, TypeError):
        return np.nan


@lru_cache(maxsize=1)
def tables() -> dict[str, pd.DataFrame]:
    races = _read("races")
    races["date"] = pd.to_datetime(races["date"], errors="coerce")

    results = _read("results")
    for c in ("grid", "positionOrder", "points", "laps"):
        results[c] = pd.to_numeric(results[c], errors="coerce")
    results["positive_grid"] = (results["grid"] > 0).astype(int)
    results = (results.sort_values(["raceId", "driverId", "positive_grid", "resultId"],
                                   ascending=[True, True, False, True])
               .drop_duplicates(["raceId", "driverId"], keep="first")
               .drop(columns=["positive_grid"]))

    quali = _read("qualifying")
    quali["position"] = pd.to_numeric(quali["position"], errors="coerce")
    quali["q1_seconds"] = quali["q1"].apply(_lap_time_to_seconds)
    anomaly = (quali["raceId"] == 255) & (quali["driverId"] == 87) & (quali["q1_seconds"] > 300)
    quali.loc[anomaly, "q1_seconds"] = np.nan
    return {"races": races, "results": results, "qualifying": quali}


# ----------------------------------------------------------------------------- M1 modelling table
@lru_cache(maxsize=1)
def modelling_table() -> pd.DataFrame:
    """Every (raceId, driverId) entry with M1's 16 features, target and context. M1 cell 97-102."""
    t = tables()
    df = t["results"].merge(t["races"][["raceId", "year", "round", "date", "circuitId"]],
                            on="raceId", how="left", validate="many_to_one")
    df["podium"] = df["positionOrder"].between(1, 3).astype(int)
    df = df.sort_values(["date", "round", "raceId", "driverId"]).reset_index(drop=True)

    q = t["qualifying"][["raceId", "driverId", "position", "q1_seconds"]].rename(
        columns={"position": "qualifying_position"})
    df = df.merge(q, on=["raceId", "driverId"], how="left", validate="one_to_one")
    df["qualifying_available"] = df["qualifying_position"].notna().astype(int)
    df["grid_missing"] = (df["grid"].isna() | (df["grid"] <= 0)).astype(int)
    df["q1_missing"] = df["q1_seconds"].isna().astype(int)

    # driver form (past races only)
    df = df.sort_values(["date", "round", "raceId", "driverId"]).reset_index(drop=True)
    g = df.groupby("driverId", sort=False)
    df["driver_prior_starts"] = g.cumcount()
    df["driver_prior_podiums"] = g["podium"].cumsum() - df["podium"]
    df["driver_career_podium_rate"] = df["driver_prior_podiums"] / df["driver_prior_starts"].replace(0, np.nan)
    df["driver_last5_podium_rate"] = df.groupby("driverId")["podium"].transform(
        lambda s: s.shift(1).rolling(window=5, min_periods=1).mean())

    # constructor form at constructor-race grain, then shifted
    cr = (df.groupby(["constructorId", "raceId", "date", "round"], as_index=False)
          .agg(constructor_race_podiums=("podium", "sum"), constructor_race_entries=("driverId", "size"))
          .sort_values(["constructorId", "date", "round", "raceId"]).reset_index(drop=True))
    cg = cr.groupby("constructorId", sort=False)
    cr["constructor_prior_entries"] = cg["constructor_race_entries"].cumsum() - cr["constructor_race_entries"]
    cr["constructor_prior_podiums"] = cg["constructor_race_podiums"].cumsum() - cr["constructor_race_podiums"]
    cr["constructor_career_podium_rate"] = (cr["constructor_prior_podiums"]
                                            / cr["constructor_prior_entries"].replace(0, np.nan))
    p5 = cr.groupby("constructorId")["constructor_race_podiums"].transform(
        lambda s: s.shift(1).rolling(5, min_periods=1).sum())
    e5 = cr.groupby("constructorId")["constructor_race_entries"].transform(
        lambda s: s.shift(1).rolling(5, min_periods=1).sum())
    cr["constructor_last5_podium_rate"] = p5 / e5.replace(0, np.nan)
    df = df.merge(cr[["constructorId", "raceId", "constructor_prior_entries",
                      "constructor_career_podium_rate", "constructor_last5_podium_rate"]],
                  on=["constructorId", "raceId"], how="left", validate="many_to_one")

    # season points before the race
    df = df.sort_values(["date", "round", "raceId", "driverId"]).reset_index(drop=True)
    df["driver_points_before_race"] = df.groupby(["year", "driverId"])["points"].cumsum() - df["points"]
    cs = (df.groupby(["year", "raceId", "constructorId", "date", "round"], as_index=False)["points"].sum()
          .sort_values(["year", "constructorId", "date", "round", "raceId"]))
    cs["constructor_points_before_race"] = cs.groupby(["year", "constructorId"])["points"].cumsum() - cs["points"]
    df = df.merge(cs[["raceId", "constructorId", "constructor_points_before_race"]],
                  on=["raceId", "constructorId"], how="left", validate="many_to_one")

    assert not df.duplicated(["raceId", "driverId"]).any()
    return df


@lru_cache(maxsize=1)
def constructor_race_table() -> pd.DataFrame:
    df = modelling_table()
    return (df.groupby(["constructorId", "raceId", "date", "round", "year"], as_index=False)
            .agg(podiums=("podium", "sum"), entries=("driverId", "size"), points=("points", "sum"))
            .sort_values(["date", "round", "raceId"]))


def training_frame() -> pd.DataFrame:
    df = modelling_table()
    return df[df["year"].between(*TRAIN_YEARS)]


@lru_cache(maxsize=1)
def training_medians() -> dict[str, float]:
    """Same numbers as the fitted SimpleImputer(strategy='median').statistics_ of the M1 pipeline."""
    return {c: float(training_frame()[c].median()) for c in FEATURE_COLUMNS}


# ----------------------------------------------------------------------------- input spec (form)
@dataclass(frozen=True)
class FeatureSpec:
    name: str
    label: str
    kind: str            # "int" | "float" | "rate" | "derived"
    lo: float
    hi: float
    help: str
    optional: bool = False   # blank allowed -> treated as missing exactly as in M1


def _q(col: str, q: float) -> float:
    s = modelling_table().loc[lambda d: d["year"] >= TRAIN_YEARS[0], col].dropna()
    return float(s.quantile(q))


@lru_cache(maxsize=1)
def feature_specs() -> dict[str, FeatureSpec]:
    """Valid ranges are taken from the 2006-2024 modelling data (the era the model was trained and
    tested on), rounded outward. Shown as limits and help text in the manual form."""
    df = modelling_table()
    era = df[df["year"] >= TRAIN_YEARS[0]]
    mx = lambda c: float(np.ceil(era[c].max()))   # noqa: E731
    specs = [
        FeatureSpec("grid", "Starting grid position", "int", 0, mx("grid"),
                    "Final starting slot. 0 = started from the pit lane (as in the data)."),
        FeatureSpec("qualifying_position", "Qualifying position", "int", 1, mx("qualifying_position"),
                    "Classified qualifying position. Leave blank if there was no qualifying record.",
                    optional=True),
        FeatureSpec("q1_seconds", "Q1 lap time (seconds)", "float",
                    float(np.floor(_q("q1_seconds", 0.0))), float(np.ceil(_q("q1_seconds", 1.0))),
                    "Best Q1 lap in seconds (e.g. 1:29.708 -> 89.708). Blank if no Q1 time.",
                    optional=True),
        FeatureSpec("driver_prior_starts", "Driver's previous race entries", "int", 0, mx("driver_prior_starts"),
                    "Career race entries before this race."),
        FeatureSpec("driver_career_podium_rate", "Driver's career podium rate", "rate", 0, 1,
                    "Share of earlier races that ended on the podium (0-1). Blank for a debut.", optional=True),
        FeatureSpec("driver_last5_podium_rate", "Driver's podium rate, last 5 races", "rate", 0, 1,
                    "0, 0.2, 0.4 ... 1.0 = podiums in the previous five races / 5. Blank for a debut.",
                    optional=True),
        FeatureSpec("constructor_prior_entries", "Team's previous car entries", "int", 0,
                    mx("constructor_prior_entries"), "All earlier car entries of this constructor."),
        FeatureSpec("constructor_career_podium_rate", "Team's historical podium rate", "rate", 0, 1,
                    "Podiums per earlier car entry (0-1). Blank for a new team.", optional=True),
        FeatureSpec("constructor_last5_podium_rate", "Team's podium rate, last 5 races", "rate", 0, 1,
                    "Podiums per car entry over the team's previous five races (0-1).", optional=True),
        FeatureSpec("driver_points_before_race", "Driver's season points before the race", "float", 0,
                    mx("driver_points_before_race"), "Points scored earlier in the same season."),
        FeatureSpec("constructor_points_before_race", "Team's season points before the race", "float", 0,
                    mx("constructor_points_before_race"), "Team points earlier in the same season."),
        FeatureSpec("year", "Season", "int", TRAIN_YEARS[0], int(df["year"].max()),
                    "2006-2024: the model was trained on 2006-2019 and tested up to 2024."),
        FeatureSpec("round", "Round of the season", "int", 1, mx("round"), "Race number within the season."),
        FeatureSpec("grid_missing", "Grid missing (derived)", "derived", 0, 1, "1 when grid is 0 or blank."),
        FeatureSpec("qualifying_available", "Qualifying available (derived)", "derived", 0, 1,
                    "1 when a qualifying position is given."),
        FeatureSpec("q1_missing", "Q1 missing (derived)", "derived", 0, 1, "1 when no Q1 time is given."),
    ]
    return {s.name: s for s in specs}


def derive_flags(values: dict[str, float]) -> dict[str, float]:
    """grid_missing / qualifying_available / q1_missing follow their inputs, as in M1's predict_podium."""
    v = dict(values)
    g, qp, q1 = v.get("grid"), v.get("qualifying_position"), v.get("q1_seconds")
    v["grid_missing"] = float(g is None or pd.isna(g) or g <= 0)
    v["qualifying_available"] = float(qp is not None and not pd.isna(qp))
    v["q1_missing"] = float(q1 is None or pd.isna(q1))
    return v


def validate(values: dict[str, float | None]) -> list[str]:
    """Missing or out-of-range values -> clear messages. Empty list = OK to predict."""
    errors = []
    for name, spec in feature_specs().items():
        if spec.kind == "derived":
            continue
        v = values.get(name)
        if v is None or (isinstance(v, float) and np.isnan(v)):
            if not spec.optional:
                errors.append(f"{spec.label} is required.")
            continue
        try:
            v = float(v)
        except (TypeError, ValueError):
            errors.append(f"{spec.label} must be a number.")
            continue
        if not spec.lo <= v <= spec.hi:
            errors.append(f"{spec.label} must be between {spec.lo:g} and {spec.hi:g} (got {v:g}).")
        elif spec.kind == "int" and v != int(v):
            errors.append(f"{spec.label} must be a whole number (got {v:g}).")
    return errors


# ----------------------------------------------------------------------------- one row
def _race_row(race_id: int) -> pd.Series:
    races = tables()["races"]
    hit = races[races["raceId"] == race_id]
    if hit.empty:
        raise KeyError(f"raceId {race_id} is not in races.csv")
    return hit.iloc[0]


def _history_features(driver_id: int, constructor_id: int, race: pd.Series) -> dict[str, float]:
    """Same formulas as modelling_table(), over races strictly before `race` (a what-if entry)."""
    df = modelling_table()
    before = df[(df["date"] < race["date"])]
    d = before[before["driverId"] == driver_id].sort_values(["date", "round", "raceId"])
    n = len(d)
    out = {
        "driver_prior_starts": float(n),
        "driver_career_podium_rate": d["podium"].sum() / n if n else np.nan,
        "driver_last5_podium_rate": d["podium"].tail(5).mean() if n else np.nan,
        "driver_points_before_race": float(d.loc[d["year"] == race["year"], "points"].sum()),
    }
    cr = constructor_race_table()
    c = cr[(cr["constructorId"] == constructor_id) & (cr["date"] < race["date"])]
    entries = c["entries"].sum()
    last5 = c.tail(5)
    out.update({
        "constructor_prior_entries": float(entries),
        "constructor_career_podium_rate": c["podiums"].sum() / entries if entries else np.nan,
        "constructor_last5_podium_rate": last5["podiums"].sum() / last5["entries"].sum() if len(last5) else np.nan,
        "constructor_points_before_race": float(c.loc[c["year"] == race["year"], "points"].sum()),
    })
    return out


def latest_constructor(driver_id: int, before_date) -> int | None:
    df = modelling_table()
    d = df[(df["driverId"] == driver_id) & (df["date"] < before_date)]
    return int(d.sort_values("date").iloc[-1]["constructorId"]) if len(d) else None


def build_features(driver: DriverRef, race: RaceRef, overrides: dict[str, float] | None = None,
                   constructor_id: int | None = None) -> tuple[FeatureRow, dict]:
    """One feature row for (driver, race). Returns (FeatureRow, info) where info carries the
    constructor used, whether the driver really entered the race, and the actual finish."""
    overrides = {k: v for k, v in (overrides or {}).items() if v is not None}
    race_s = _race_row(race.raceId)
    df = modelling_table()
    hit = df[(df["raceId"] == race.raceId) & (df["driverId"] == driver.driverId)]
    values: dict[str, float] = {}
    source: dict[str, str] = {}
    info = {"entered": not hit.empty, "actual_finish": None, "constructorId": None, "notes": []}

    if not hit.empty:                       # real entry -> M1's own row
        row = hit.iloc[0]
        info["constructorId"] = int(row["constructorId"])
        info["actual_finish"] = str(row["positionText"]) if pd.notna(row["positionText"]) else None
        info["actual_position"] = int(row["positionOrder"]) if pd.notna(row["positionOrder"]) else None
        for c in FEATURE_COLUMNS:
            values[c] = float(row[c]) if pd.notna(row[c]) else np.nan
            source[c] = "computed"
    else:                                    # what-if -> same formulas over earlier races
        cid = constructor_id or latest_constructor(driver.driverId, race_s["date"])
        if cid is None:
            info["notes"].append("No earlier race for this driver: form features left blank.")
            cid = -1
        else:
            info["notes"].append("The driver did not enter this race: features computed from earlier "
                                 "races only; grid and qualifying are defaults unless you set them.")
        info["constructorId"] = cid
        values.update(_history_features(driver.driverId, cid, race_s))
        for c in values:
            source[c] = "computed"
        med = training_medians()
        for c in ("grid", "qualifying_position", "q1_seconds"):
            values[c] = med[c]
            source[c] = "default"
        values["year"], values["round"] = float(race_s["year"]), float(race_s["round"])
        source["year"] = source["round"] = "computed"

    for k, v in overrides.items():           # what the user said in chat / typed in the form
        if k in FEATURE_COLUMNS:
            values[k] = float(v)
            source[k] = "user"
    values = derive_flags(values)
    for c in DERIVED:
        source.setdefault(c, "computed")
    return FeatureRow(values={c: values[c] for c in FEATURE_COLUMNS}, source=source,
                      driver=driver, race=race), info


def default_row() -> FeatureRow:
    """Manual mode start: training medians, all marked default (grey)."""
    v = derive_flags(training_medians())
    return FeatureRow(values={c: v[c] for c in FEATURE_COLUMNS}, source={c: "default" for c in FEATURE_COLUMNS})
