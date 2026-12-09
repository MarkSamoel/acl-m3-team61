"""
Milestone 2 - Formula 1 Knowledge Graph
Builds the KG in Neo4j from the CSV files located in the same directory as this script.

Re-running the script does not create duplicate nodes or relationships:
every node is MERGEd on its unique identifier (backed by a uniqueness constraint)
and every relationship is MERGEd between already-existing nodes.
"""

import csv
import os
from datetime import date

from neo4j import GraphDatabase

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
BATCH_SIZE = 5000


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
def read_config(path=os.path.join(BASE_DIR, "config.txt")):
    """Read config.txt as KEY=VALUE pairs, looked up by key (not by line number)."""
    config = {}
    with open(path, "r", encoding="utf-8-sig") as f:
        for line in f:
            line = line.strip()
            if not line or "=" not in line:
                continue
            key, value = line.split("=", 1)
            config[key.strip().upper()] = value.strip()
    return config


# ---------------------------------------------------------------------------
# Value conversion (missing values are omitted, never stored)
# ---------------------------------------------------------------------------
def is_missing(value):
    return value is None or value.strip() == "" or value.strip() == "\\N"


def to_int(value):
    return None if is_missing(value) else int(float(value))


def to_float(value):
    return None if is_missing(value) else float(value)


def to_str(value):
    return None if is_missing(value) else value


def to_date(value):
    return None if is_missing(value) else date.fromisoformat(value.strip())


def clean(props):
    """Drop properties whose value is missing so they are not stored."""
    return {k: v for k, v in props.items() if v is not None}


def read_csv(name):
    with open(os.path.join(BASE_DIR, name), "r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


# ---------------------------------------------------------------------------
# Row builders: CSV row -> {key, props, (foreign keys)}
# ---------------------------------------------------------------------------
def driver_rows():
    rows = []
    for r in read_csv("drivers.csv"):
        rows.append({
            "driverId": to_int(r["driverId"]),
            "props": clean({
                "driverRef": to_str(r["driverRef"]),
                "number": to_int(r["number"]),
                "code": to_str(r["code"]),
                "forename": to_str(r["forename"]),
                "surname": to_str(r["surname"]),
                "dob": to_date(r["dob"]),
                "nationality": to_str(r["nationality"]),
            }),
        })
    return rows


def constructor_rows():
    rows = []
    for r in read_csv("constructors.csv"):
        rows.append({
            "constructorId": to_int(r["constructorId"]),
            "props": clean({
                "constructorRef": to_str(r["constructorRef"]),
                "constructor_name": to_str(r["name"]),
                "constructor_nationality": to_str(r["nationality"]),
            }),
        })
    return rows


def circuit_rows():
    rows = []
    for r in read_csv("circuits.csv"):
        rows.append({
            "circuitId": to_int(r["circuitId"]),
            "props": clean({
                "circuitRef": to_str(r["circuitRef"]),
                "circuit_name": to_str(r["name"]),
                "circuit_loc": to_str(r["location"]),
                "circuit_country": to_str(r["country"]),
                "lat": to_float(r["lat"]),
                "lng": to_float(r["lng"]),
                "alt": to_int(r["alt"]),
            }),
        })
    return rows


def season_rows():
    return [{"year": to_int(r["year"])} for r in read_csv("seasons.csv")]


def status_rows():
    rows = []
    for r in read_csv("status.csv"):
        rows.append({
            "statusId": to_int(r["statusId"]),
            "props": clean({"status": to_str(r["status"])}),
        })
    return rows


def race_rows():
    rows = []
    for r in read_csv("races.csv"):
        rows.append({
            "raceId": to_int(r["raceId"]),
            "circuitId": to_int(r["circuitId"]),
            "year": to_int(r["year"]),
            "props": clean({
                "year": to_int(r["year"]),
                "round": to_int(r["round"]),
                "name": to_str(r["name"]),
                "date": to_date(r["date"]),
                "time": to_str(r["time"]),
            }),
        })
    return rows


def result_rows():
    rows = []
    for r in read_csv("results.csv"):
        rows.append({
            "resultId": to_int(r["resultId"]),
            "raceId": to_int(r["raceId"]),
            "driverId": to_int(r["driverId"]),
            "constructorId": to_int(r["constructorId"]),
            "statusId": to_int(r["statusId"]),
            "props": clean({
                "number": to_int(r["number"]),
                "grid": to_int(r["grid"]),
                "position": to_int(r["position"]),
                "positionText": to_str(r["positionText"]),
                "positionOrder": to_int(r["positionOrder"]),
                "points": to_float(r["points"]),
                "laps": to_int(r["laps"]),
                "time": to_str(r["time"]),
                "milliseconds": to_int(r["milliseconds"]),
                "fastestLap": to_int(r["fastestLap"]),
                "rank": to_int(r["rank"]),
                "fastestLapTime": to_str(r["fastestLapTime"]),
                "fastestLapSpeed": to_float(r["fastestLapSpeed"]),
            }),
        })
    return rows


def qualifying_rows():
    rows = []
    for r in read_csv("qualifying.csv"):
        rows.append({
            "qualifyId": to_int(r["qualifyId"]),
            "raceId": to_int(r["raceId"]),
            "driverId": to_int(r["driverId"]),
            "constructorId": to_int(r["constructorId"]),
            "props": clean({
                "number": to_int(r["number"]),
                "position": to_int(r["position"]),
                "q1": to_str(r["q1"]),
                "q2": to_str(r["q2"]),
                "q3": to_str(r["q3"]),
            }),
        })
    return rows


def pitstop_rows():
    rows = []
    for r in read_csv("pit_stops.csv"):
        race_id = to_int(r["raceId"])
        driver_id = to_int(r["driverId"])
        stop = to_int(r["stop"])
        rows.append({
            "eventId": f"{race_id}:{driver_id}:{stop}",
            "raceId": race_id,
            "driverId": driver_id,
            "props": clean({
                "stop": stop,
                "lap": to_int(r["lap"]),
                "time": to_str(r["time"]),
                "duration": to_str(r["duration"]),
                "milliseconds": to_int(r["milliseconds"]),
            }),
        })
    return rows


# ---------------------------------------------------------------------------
# Cypher
# ---------------------------------------------------------------------------
CONSTRAINTS = [
    "CREATE CONSTRAINT driver_id IF NOT EXISTS FOR (n:Driver) REQUIRE n.driverId IS UNIQUE",
    "CREATE CONSTRAINT constructor_id IF NOT EXISTS FOR (n:Constructor) REQUIRE n.constructorId IS UNIQUE",
    "CREATE CONSTRAINT circuit_id IF NOT EXISTS FOR (n:Circuit) REQUIRE n.circuitId IS UNIQUE",
    "CREATE CONSTRAINT season_year IF NOT EXISTS FOR (n:Season) REQUIRE n.year IS UNIQUE",
    "CREATE CONSTRAINT status_id IF NOT EXISTS FOR (n:Status) REQUIRE n.statusId IS UNIQUE",
    "CREATE CONSTRAINT race_id IF NOT EXISTS FOR (n:Race) REQUIRE n.raceId IS UNIQUE",
    "CREATE CONSTRAINT result_id IF NOT EXISTS FOR (n:Result) REQUIRE n.resultId IS UNIQUE",
    "CREATE CONSTRAINT qualify_id IF NOT EXISTS FOR (n:Qualifying) REQUIRE n.qualifyId IS UNIQUE",
    "CREATE CONSTRAINT pitstop_event_id IF NOT EXISTS FOR (n:PitStop) REQUIRE n.eventId IS UNIQUE",
]

# Entity nodes
Q_DRIVERS = """
UNWIND $rows AS row
MERGE (n:Driver {driverId: row.driverId})
SET n += row.props
"""

Q_CONSTRUCTORS = """
UNWIND $rows AS row
MERGE (n:Constructor {constructorId: row.constructorId})
SET n += row.props
"""

Q_CIRCUITS = """
UNWIND $rows AS row
MERGE (n:Circuit {circuitId: row.circuitId})
SET n += row.props
"""

Q_SEASONS = """
UNWIND $rows AS row
MERGE (n:Season {year: row.year})
"""

Q_STATUSES = """
UNWIND $rows AS row
MERGE (n:Status {statusId: row.statusId})
SET n += row.props
"""

Q_RACES = """
UNWIND $rows AS row
MERGE (n:Race {raceId: row.raceId})
SET n += row.props
"""

Q_RACE_AT_CIRCUIT = """
UNWIND $rows AS row
MATCH (r:Race {raceId: row.raceId})
MATCH (c:Circuit {circuitId: row.circuitId})
MERGE (r)-[:AT_CIRCUIT]->(c)
"""

Q_RACE_IN_SEASON = """
UNWIND $rows AS row
MATCH (r:Race {raceId: row.raceId})
MATCH (s:Season {year: row.year})
MERGE (r)-[:IN_SEASON]->(s)
"""

# Fact nodes
Q_RESULTS = """
UNWIND $rows AS row
MERGE (n:Result {resultId: row.resultId})
SET n += row.props
"""

Q_QUALIFYING = """
UNWIND $rows AS row
MERGE (n:Qualifying {qualifyId: row.qualifyId})
SET n += row.props
"""

Q_PITSTOPS = """
UNWIND $rows AS row
MERGE (n:PitStop {eventId: row.eventId})
SET n += row.props
"""


def rel_query(fact_label, fact_key, rel_type, parent_label, parent_key, row_key):
    return f"""
UNWIND $rows AS row
MATCH (f:{fact_label} {{{fact_key}: row.{fact_key}}})
MATCH (p:{parent_label} {{{parent_key}: row.{row_key}}})
MERGE (f)-[:{rel_type}]->(p)
"""


# (fact label, fact key, relationship, parent label, parent key, row field)
RESULT_RELS = [
    ("Result", "resultId", "FOR_RACE", "Race", "raceId", "raceId"),
    ("Result", "resultId", "BY_DRIVER", "Driver", "driverId", "driverId"),
    ("Result", "resultId", "FOR_CONSTRUCTOR", "Constructor", "constructorId", "constructorId"),
    ("Result", "resultId", "HAS_STATUS", "Status", "statusId", "statusId"),
]
QUALIFYING_RELS = [
    ("Qualifying", "qualifyId", "FOR_RACE", "Race", "raceId", "raceId"),
    ("Qualifying", "qualifyId", "BY_DRIVER", "Driver", "driverId", "driverId"),
    ("Qualifying", "qualifyId", "FOR_CONSTRUCTOR", "Constructor", "constructorId", "constructorId"),
]
PITSTOP_RELS = [
    ("PitStop", "eventId", "FOR_RACE", "Race", "raceId", "raceId"),
    ("PitStop", "eventId", "BY_DRIVER", "Driver", "driverId", "driverId"),
]


# ---------------------------------------------------------------------------
# Execution helpers
# ---------------------------------------------------------------------------
def run_batches(session, query, rows, label):
    for start in range(0, len(rows), BATCH_SIZE):
        session.run(query, rows=rows[start:start + BATCH_SIZE]).consume()
    print(f"  {label}: {len(rows)} rows processed")


def build_graph(session):
    print("Creating constraints...")
    for q in CONSTRAINTS:
        session.run(q).consume()

    # 1) Parent (entity) nodes first
    print("Creating entity nodes...")
    run_batches(session, Q_DRIVERS, driver_rows(), "Driver")
    run_batches(session, Q_CONSTRUCTORS, constructor_rows(), "Constructor")
    run_batches(session, Q_CIRCUITS, circuit_rows(), "Circuit")
    run_batches(session, Q_SEASONS, season_rows(), "Season")
    run_batches(session, Q_STATUSES, status_rows(), "Status")
    races = race_rows()
    run_batches(session, Q_RACES, races, "Race")

    print("Creating Race relationships...")
    run_batches(session, Q_RACE_AT_CIRCUIT, races, "(Race)-[:AT_CIRCUIT]->(Circuit)")
    run_batches(session, Q_RACE_IN_SEASON, races, "(Race)-[:IN_SEASON]->(Season)")

    # 2) Fact nodes and their relationships to the parents
    print("Creating fact nodes and relationships...")
    for node_query, rows, rels, label in [
        (Q_RESULTS, result_rows(), RESULT_RELS, "Result"),
        (Q_QUALIFYING, qualifying_rows(), QUALIFYING_RELS, "Qualifying"),
        (Q_PITSTOPS, pitstop_rows(), PITSTOP_RELS, "PitStop"),
    ]:
        run_batches(session, node_query, rows, label)
        for rel in rels:
            run_batches(session, rel_query(*rel), rows, f"({rel[0]})-[:{rel[2]}]->({rel[3]})")


def main():
    config = read_config()
    uri = config["URI"]
    username = config["USERNAME"]
    password = config["PASSWORD"]
    database = config.get("DATABASE") or None  # use DATABASE if given, else server default

    driver = GraphDatabase.driver(uri, auth=(username, password))
    try:
        driver.verify_connectivity()
        with driver.session(database=database) as session:
            build_graph(session)
            nodes = session.run("MATCH (n) RETURN count(n) AS c").single()["c"]
            rels = session.run("MATCH ()-[r]->() RETURN count(r) AS c").single()["c"]
            print(f"Done. Nodes: {nodes}, Relationships: {rels}")
    finally:
        driver.close()


if __name__ == "__main__":
    main()
