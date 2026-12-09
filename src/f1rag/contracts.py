"""
contracts.py - ACL Milestone 3, Team 61. THE shared interface between the four parts.

Put this file at  src/f1rag/contracts.py  on branch Milestone3 before anyone writes code.
Everyone imports from here. Change it ONLY through a PR that all four approve,
because every part depends on these names.

Flow of one chat turn (owner in brackets):
  message
    -> classify_intent(message, session)            [Mark]   -> IntentResult
    -> extract_entities(message, intent)            [Mark]   -> Entities | Clarification
    -> session.merge(intent, entities)              [Karim]  -> Entities (with cache)
    -> retrieve(intent, entities)                   [Amr]    -> Retrieval | Clarification
    -> answer(question, intent, entities, retrieval, model_ids)   [Loay] -> list[LLMAnswer]
    -> log + render                                 [Karim]  -> TurnResult
Prediction path:
    -> build_features(driverId, raceId, overrides)  [Amr]    -> FeatureRow
    -> predict(FeatureRow)                          [Amr]    -> Prediction (+ live SHAP/LIME)
    -> explain(Prediction, facts, model_id)         [Loay]   -> LLMAnswer
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Optional

# --------------------------------------------------------------------------
# Intent labels: FROZEN on 4 Dec. 10 question types + podium_prediction + out_of_scope = 12
# --------------------------------------------------------------------------
Intent = Literal[
    "driver_season_stats",      # driver + season: points / wins / podiums / avg_finish
    "driver_circuit_record",    # driver + circuit (+before year): wins / podiums / starts / avg_finish
    "driver_career",            # driver: career wins / poles / podiums / first_last_win
    "constructor_performance",  # constructor + season|range: points / wins / reliability / podiums
    "teammate_h2h",             # 2 drivers (+constructor, +range): finished_ahead / outqualified / shared_races / points
    "race_result",              # race (GP + year): winner / podium / fastest_lap / dnfs
    "circuit_info",             # circuit: location / races_held / first_last_year / most_wins
    "qualifying_grid",          # race or driver+season: pole / grid_gain / q3_appearances / pole_count
    "pit_stops",                # race (+driver): fastest_stop / avg_stops / driver_stops / team_avg
    "season_history",           # season(s): points_leader / drivers_count / team_changes / races_count
    "podium_prediction",        # -> prediction view
    "out_of_scope",             # -> refusal, NO retrieval trace
]
INTENTS: tuple[str, ...] = Intent.__args__  # type: ignore[attr-defined]

Metric = str  # free string, but each intent documents its allowed metrics in registry.py

Route = Literal["qa", "predict", "oos", "clarify", "rephrase", "no_data"]


# --------------------------------------------------------------------------
# Entities (Mark produces, Karim merges with the cache, Amr consumes)
# --------------------------------------------------------------------------
@dataclass
class DriverRef:
    driverId: int
    name: str                      # "Lewis Hamilton"


@dataclass
class ConstructorRef:
    constructorId: int
    name: str                      # "Red Bull"


@dataclass
class CircuitRef:
    circuitId: int
    name: str                      # "Silverstone Circuit"


@dataclass
class RaceRef:
    raceId: int
    name: str                      # "British Grand Prix"
    year: int
    date: str                      # ISO "2019-07-14" (Race.date in the KG is a Neo4j date)


@dataclass
class Entities:
    drivers: list[DriverRef] = field(default_factory=list)   # 0, 1 or 2 (h2h)
    constructor: Optional[ConstructorRef] = None
    circuit: Optional[CircuitRef] = None
    race: Optional[RaceRef] = None
    season: Optional[int] = None
    year_from: Optional[int] = None
    year_to: Optional[int] = None
    before_year: Optional[int] = None    # "before 2020" -> 2020 (exclusive)
    metric: Optional[Metric] = None
    # prediction-only, user-supplied pre-race values ("starting P3", "qualified 2nd")
    grid: Optional[int] = None
    qualifying_position: Optional[int] = None

    def named_slots(self) -> set[str]:
        """Slots that this message actually filled (used by the cache merge)."""
        return {k for k, v in self.__dict__.items() if v not in (None, [], "")}


@dataclass
class Clarification:
    slot: str                      # "driver", "season", "circuit", ...
    question: str                  # "Which Schumacher: Michael, Ralf or Mick?"
    options: list[Any] = field(default_factory=list)   # candidate refs for the slot


@dataclass
class IntentResult:
    label: Optional[str]           # one of INTENTS, or None when needs_rephrase
    score: float
    second_label: Optional[str]
    second_score: float
    method: Literal["rules", "embedding", "llm", "followup_cache"]
    needs_rephrase: bool = False
    is_followup: bool = False


# --------------------------------------------------------------------------
# Retrieval (Amr produces)
# --------------------------------------------------------------------------
@dataclass
class GraphNode:
    id: str                        # elementId or "Driver:1"
    label: str                     # "Driver"
    caption: str                   # "Lewis Hamilton"
    props: dict[str, Any] = field(default_factory=dict)


@dataclass
class GraphEdge:
    source: str
    target: str
    type: str                      # "BY_DRIVER"

    def statement(self, labels: dict[str, str]) -> str:
        """'(Result)-[:BY_DRIVER]->(Driver)' for the trace."""
        return f"({labels[self.source]})-[:{self.type}]->({labels[self.target]})"


@dataclass
class Retrieval:
    template_id: str               # "driver_circuit_record.wins"
    cypher: str
    params: dict[str, Any]
    columns: list[str]
    rows: list[dict[str, Any]]
    empty: bool
    is_graph: bool                 # True -> UI must draw the subgraph + node/edge tables
    nodes: list[GraphNode] = field(default_factory=list)
    edges: list[GraphEdge] = field(default_factory=list)
    scope_note: str = ""           # "Data: 1950-2024 snapshot; pit stops only from 2011"
    fallback_text: str = ""        # deterministic sentence from the rows (shown on API error)


# --------------------------------------------------------------------------
# LLM (Loay produces)
# --------------------------------------------------------------------------
@dataclass
class LLMAnswer:
    model_id: str                  # "groq/llama-3.3-70b-versatile"
    ok: bool                       # False -> UI shows ONLY "API connection error" + fallback_text
    text: str
    prompt: str
    latency_s: float
    tokens_in: int
    tokens_out: int
    tokens_estimated: bool = False


# --------------------------------------------------------------------------
# Prediction (Amr produces, Loay explains, Karim renders)
# --------------------------------------------------------------------------
FEATURE_COLUMNS: tuple[str, ...] = (      # exact MS1 order - do not reorder
    "grid", "grid_missing",
    "qualifying_position", "q1_seconds", "qualifying_available", "q1_missing",
    "driver_prior_starts", "driver_career_podium_rate", "driver_last5_podium_rate",
    "constructor_prior_entries", "constructor_career_podium_rate", "constructor_last5_podium_rate",
    "driver_points_before_race", "constructor_points_before_race",
    "year", "round",
)


@dataclass
class FeatureRow:
    values: dict[str, float]                       # all 16 FEATURE_COLUMNS
    source: dict[str, Literal["user", "computed", "default"]]   # "default" -> shown in gray
    driver: Optional[DriverRef] = None
    race: Optional[RaceRef] = None


@dataclass
class Contribution:
    feature: str
    value: float                   # the feature's input value
    shap: float                    # signed contribution (log-odds for LinearExplainer)
    prob_points: float             # approx. change in podium probability, percentage points


@dataclass
class Prediction:
    probability: float
    predicted_class: Literal["podium", "not podium"]
    threshold: float               # 0.29 (MS1 Logistic Regression)
    model_name: str                # "Logistic Regression (MS1, Kaggle v13)"
    top_positive: list[Contribution]
    top_negative: list[Contribution]
    lime_weights: list[tuple[str, float]]
    lime_fidelity: float
    plot_png: bytes                # SHAP waterfall/bar for the UI
    actual_finish: Optional[str] = None   # positionText from the KG if the race is known
    global_shap: list[tuple[str, float]] = field(default_factory=list)  # MS1 shap_importance.csv
    graph_facts: list[Retrieval] = field(default_factory=list)          # strictly before race date


# --------------------------------------------------------------------------
# One full turn (Karim produces, everything is logged)
# --------------------------------------------------------------------------
@dataclass
class TurnResult:
    message: str
    route: Route
    intent: Optional[IntentResult]
    entities: Optional[Entities]
    clarification: Optional[Clarification] = None
    retrieval: Optional[Retrieval] = None
    answers: list[LLMAnswer] = field(default_factory=list)
    refusal_text: str = ""
    prediction_prefill: Optional[FeatureRow] = None


OOS_REFUSAL = ("I don't have the knowledge to answer that. I can only answer Formula 1 "
               "questions that the knowledge graph (1950-2024 results, qualifying and pit stops) covers.")
NO_DATA = "The knowledge graph has no data for that question."
API_ERROR = "API connection error"
