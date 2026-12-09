"""
retrieve.py - (intent, metric, entities) -> Retrieval. Extracted entities become Cypher
$parameters; the matching template runs; empty results are reported, never filled in.
"""
from __future__ import annotations

from typing import Any

from f1rag.contracts import NO_DATA, Entities, GraphEdge, GraphNode, Retrieval
from f1rag.intents.labels import METRICS

from .db import run
from .templates import FACTS, NON_STARTS, NON_TECHNICAL, T, Template


def build_params(ent: Entities) -> dict[str, Any]:
    d = ent.drivers
    p = {
        "driverId": d[0].driverId if d else None,
        "driver2Id": d[1].driverId if len(d) > 1 else None,
        "constructorId": ent.constructor.constructorId if ent.constructor else None,
        "circuitId": ent.circuit.circuitId if ent.circuit else None,
        "raceId": ent.race.raceId if ent.race else None,
        "season": ent.season, "year_from": ent.year_from, "year_to": ent.year_to,
        "before_year": ent.before_year, "before_date": None,
        "non_starts": NON_STARTS, "non_technical": NON_TECHNICAL,
    }
    return p


def _adjust(intent: str, metric: str, p: dict, ent: Entities) -> dict:
    """Small, documented parameter rules per question type."""
    if intent == "season_history" and metric == "team_changes" and p["year_from"] is None and p["season"]:
        p["year_from"], p["year_to"] = p["season"] - 1, p["season"]      # "team changes in 2021" -> 2020->2021
    if intent == "season_history" and metric != "team_changes" and p["season"] is None:
        p["season"] = p["year_to"] or p["year_from"]
    if intent in ("driver_season_stats", "qualifying_grid") and p["season"] is None and ent.race:
        p["season"] = ent.race.year                                       # "Q3s in the 2021 Monza GP season"
    if intent == "season_history" and metric == "team_changes":
        p["season"] = None
    return p


def _graph(t: Template, rows: list[dict]) -> tuple[list[GraphNode], list[GraphEdge]]:
    if not t.graph:
        return [], []
    nodes: dict[str, GraphNode] = {}
    edges: dict[tuple, GraphEdge] = {}
    for r in rows:
        ids = {}
        for alias, (label, id_col, cap_col) in t.graph["nodes"].items():
            key = r.get(id_col)
            if key is None:
                continue
            nid = f"{label}:{key}"
            ids[alias] = nid
            if nid not in nodes:
                cap = r.get(cap_col)
                nodes[nid] = GraphNode(nid, label, f"{label} {cap}" if label in ("Result", "PitStop", "Qualifying")
                                       and cap is not None else str(cap if cap is not None else key),
                                       {id_col: key})
        for a, typ, b in t.graph["edges"]:
            if a in ids and b in ids:
                edges[(ids[a], typ, ids[b])] = GraphEdge(ids[a], ids[b], typ)
    return list(nodes.values()), list(edges.values())


def _execute(t: Template, params: dict) -> Retrieval:
    columns, rows = run(t.cypher, params)
    empty = t.empty_when(rows)
    nodes, edges = _graph(t, rows) if not empty else ([], [])
    used = {k: v for k, v in params.items() if f"${k}" in t.cypher}
    return Retrieval(template_id=t.id, cypher=t.cypher.strip(), params=used, columns=columns,
                     rows=rows, empty=empty, is_graph=bool(t.graph) and not empty,
                     nodes=nodes, edges=edges, scope_note=t.scope,
                     fallback_text=NO_DATA if empty else t.say(rows))


def template_for(intent: str, metric: str | None) -> Template:
    metric = metric or METRICS[intent][0]
    return T[intent, metric]


def retrieve(intent: str, metric: str | None, ent: Entities) -> Retrieval:
    metric = metric or METRICS[intent][0]
    t = T[intent, metric]
    params = _adjust(intent, metric, build_params(ent), ent)
    return _execute(t, params)


def pre_race_facts(driver_id: int, constructor_id: int | None, circuit_id: int | None,
                   race_date: str, race_year: int) -> list[Retrieval]:
    """Graph facts for the explanation, restricted to races strictly before `race_date`."""
    base = {"driverId": driver_id, "constructorId": constructor_id, "circuitId": circuit_id,
            "before_date": race_date, "year_from": race_year - 2, "non_starts": NON_STARTS}
    out = []
    for key in ("driver_at_circuit", "driver_recent_form", "constructor_reliability"):
        if key == "driver_at_circuit" and circuit_id is None:
            continue
        if key == "constructor_reliability" and constructor_id is None:
            continue
        try:
            r = _execute(FACTS[key], dict(base))
        except Exception:
            continue
        if not r.empty:
            out.append(r)
    return out
