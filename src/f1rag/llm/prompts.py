"""
prompts.py - the grounded-answer prompt (brief 3.a) and the prediction-explanation prompt (4.c).

Grounded answer = three parts:
  PERSONA  (system message)  who is speaking and for whom
  CONTEXT  (user message)    question, detected intent, extracted entities, data scope, results
  TASK     (user message)    use only the context, quote numbers exactly, say when insufficient,
                             state the scope, add no count or name that is not in the context
Few-shot = the same prompt with worked example answers inserted as earlier chat turns.
Task versions: "v1" = first run; "v2" = the improvement made after measuring v1 (see report).
"""
from __future__ import annotations

import json

from f1rag.contracts import Entities, Prediction, Retrieval

PERSONA = (
    "You are Pit Wall, the Formula 1 statistics analyst of a fan assistant. You speak to Formula 1 "
    "fans in a friendly, conversational tone, but you are strictly factual: every number and name "
    "you say comes from the knowledge-graph results you are handed, never from memory.")

TASKS = {
    "v1": (
        "Answer the user's question using ONLY the results in the context.\n"
        "- Quote numbers exactly as they appear in the results.\n"
        "- If the results do not contain what the question asks, say that the data does not cover it.\n"
        "- In one short phrase, state the scope of the figures (what the data covers or excludes), "
        "using the data scope line.\n"
        "- Do not add any count, name, date or fact that is not in the context.\n"
        "- Be conversational but precise: at most 3 sentences."),
    "v2": (
        "Answer the user's question using ONLY the results in the context.\n"
        "- FIRST check that the results contain the exact quantity the question asks for (for example "
        "salary, overtakes, tyres, weather or fastest laps are NOT points, places gained or wins). If they "
        "do not, your first sentence must say the knowledge graph does not cover it, and you must not "
        "reuse another number from the results as the answer.\n"
        "- Quote numbers exactly as they appear in the results (keep decimals such as 184.0 or 6.63; "
        "do not round, convert or compute new numbers such as differences, totals or percentages).\n"
        "- Mention only drivers, teams, races and circuits that appear in the results or entities.\n"
        "- Do NOT add background knowledge: no championship titles, records, nicknames, team history, "
        "reasons or adjectives about drivers that are not in the results.\n"
        "- If the results do not contain what the question asks, say that the data does not cover it.\n"
        "- End with one short sentence on the scope of the figures, taken from the data scope line.\n"
        "- Be conversational but precise: at most 3 sentences."),
}
DEFAULT_TASK = "v2"


def _visible(row: dict) -> dict:
    """Hide internal graph ids (…Id columns) from the language model."""
    return {k: v for k, v in row.items() if not k.endswith("Id")}


def entities_text(e: Entities) -> str:
    parts = []
    if e.drivers:
        parts.append("drivers=" + ", ".join(d.name for d in e.drivers))
    if e.constructor:
        parts.append(f"constructor={e.constructor.name}")
    if e.circuit:
        parts.append(f"circuit={e.circuit.name}")
    if e.race:
        parts.append(f"race={e.race.year} {e.race.name}")
    for k in ("season", "year_from", "year_to", "before_year"):
        v = getattr(e, k)
        if v is not None:
            parts.append(f"{k}={v}")
    return "; ".join(parts) or "none"


def context_block(question: str, intent: str, metric: str | None, ent: Entities, r: Retrieval) -> str:
    rows = [_visible(x) for x in r.rows]
    return (f"Question: {question}\n"
            f"Detected intent: {intent} (metric: {metric})\n"
            f"Extracted entities: {entities_text(ent)}\n"
            f"Data scope: {r.scope_note}\n"
            f"Results ({len(rows)} row{'s' if len(rows) != 1 else ''}):\n"
            + "\n".join(json.dumps(x, ensure_ascii=False) for x in rows))


def _user(context: str, task: str) -> str:
    return f"### Context\n{context}\n\n### Task\n{task}"


# Worked examples (real graph results; questions NOT in the evaluation sets).
FEW_SHOT = [
    ("Question: How many podiums has Perez scored in Baku?\n"
     "Detected intent: driver_circuit_record (metric: podiums)\n"
     "Extracted entities: drivers=Sergio Pérez; circuit=Baku City Circuit\n"
     "Data scope: Counts come from Grand Prix results in the graph (1950-2024 seasons).\n"
     "Results (1 row):\n"
     '{"driver": "Sergio Pérez", "circuit": "Baku City Circuit", "starts": 8, "podiums": 5, '
     '"podium_years": [2016, 2018, 2021, 2022, 2023]}',
     "Sergio Pérez has 5 podiums from 8 starts at Baku City Circuit, in 2016, 2018, 2021, 2022 and 2023. "
     "These counts cover Grand Prix results in the knowledge graph (1950-2024)."),
    ("Question: Who led the points in 2010?\n"
     "Detected intent: season_history (metric: points_leader)\n"
     "Extracted entities: season=2010\n"
     "Data scope: Points are summed from Grand Prix results in the graph (1950-2024). Sprint-race points "
     "are not in the graph, so totals from 2021 on can be lower than official standings.\n"
     "Results (3 rows):\n"
     '{"season": 2010, "driver": "Sebastian Vettel", "points": 256.0, "wins": 5}\n'
     '{"season": 2010, "driver": "Fernando Alonso", "points": 252.0, "wins": 5}\n'
     '{"season": 2010, "driver": "Mark Webber", "points": 242.0, "wins": 4}',
     "Sebastian Vettel led 2010 with 256.0 points and 5 wins, ahead of Fernando Alonso (252.0) and "
     "Mark Webber (242.0). The totals are summed from Grand Prix results in the graph."),
    ("Question: How many fastest laps did Perez set in Baku?\n"
     "Detected intent: driver_circuit_record (metric: podiums)\n"
     "Extracted entities: drivers=Sergio Pérez; circuit=Baku City Circuit\n"
     "Data scope: Counts come from Grand Prix results in the graph (1950-2024 seasons).\n"
     "Results (1 row):\n"
     '{"driver": "Sergio Pérez", "circuit": "Baku City Circuit", "starts": 8, "podiums": 5}',
     "The results I have for Sergio Pérez at Baku City Circuit cover his 8 starts and 5 podiums, but not "
     "fastest laps, so I can't answer that from the knowledge graph."),
]
# v2 (improvement after the first run): two more refusal examples, because the weakest v1 metric was
# refusing when the rows cannot answer. They use quantities NOT in the evaluation probes.
FEW_SHOT_V2_EXTRA = [
    ("Question: How many laps did Vettel lead in 2010?\n"
     "Detected intent: driver_season_stats (metric: wins)\n"
     "Extracted entities: drivers=Sebastian Vettel; season=2010\n"
     "Data scope: Counts come from Grand Prix results in the graph (1950-2024 seasons).\n"
     "Results (1 row):\n"
     '{"driver": "Sebastian Vettel", "season": 2010, "races": 19, "wins": 5}',
     "The knowledge graph does not record laps led, so I can't tell you that. What it does have: "
     "Sebastian Vettel won 5 of 19 races in 2010."),
    ("Question: Which engine did Williams use in 2015?\n"
     "Detected intent: constructor_performance (metric: points)\n"
     "Extracted entities: constructor=Williams; season=2015\n"
     "Data scope: Points are summed from Grand Prix results in the graph (1950-2024).\n"
     "Results (1 row):\n"
     '{"constructor": "Williams", "from_year": 2015, "to_year": 2015, "races": 19, "car_entries": 38, '
     '"points": 257.0}',
     "The knowledge graph does not cover engine suppliers, so I can't answer that. It only has Williams' "
     "results, for example 257.0 points from 19 races in 2015."),
]


def answer_messages(question: str, intent: str, metric: str | None, ent: Entities, r: Retrieval,
                    few_shot: bool = True, task_version: str = DEFAULT_TASK) -> list[dict]:
    task = TASKS[task_version]
    msgs = [{"role": "system", "content": PERSONA}]
    if few_shot:
        for ctx, ans in FEW_SHOT + (FEW_SHOT_V2_EXTRA if task_version == "v2" else []):
            msgs += [{"role": "user", "content": _user(ctx, task)}, {"role": "assistant", "content": ans}]
    msgs.append({"role": "user", "content": _user(context_block(question, intent, metric, ent, r), task)})
    return msgs


def render(messages: list[dict]) -> str:
    """The exact prompt, as logged and shown in the trace."""
    return "\n\n".join(f"[{m['role'].upper()}]\n{m['content']}" for m in messages)


# ------------------------------------------------------------------ prediction explanation
FEATURE_NAMES = {
    "grid": "starting grid position", "grid_missing": "missing grid flag",
    "qualifying_position": "qualifying position", "q1_seconds": "Q1 lap time",
    "qualifying_available": "qualifying record available", "q1_missing": "missing Q1 time flag",
    "driver_prior_starts": "driver's previous race entries",
    "driver_career_podium_rate": "driver's career podium rate",
    "driver_last5_podium_rate": "driver's podium rate in the last 5 races",
    "constructor_prior_entries": "team's previous car entries",
    "constructor_career_podium_rate": "team's historical podium rate",
    "constructor_last5_podium_rate": "team's podium rate in the last 5 races",
    "driver_points_before_race": "driver's season points before the race",
    "constructor_points_before_race": "team's season points before the race",
    "year": "season (year)", "round": "round of the season",
}

EXPLAIN_PERSONA = (
    "You are Pit Wall, explaining a podium-prediction model to Formula 1 fans who are not data "
    "scientists. You are honest about what a model can and cannot say.")

EXPLAIN_TASK = (
    "Write a short explanation (90-160 words) of this prediction for a non-technical F1 fan.\n"
    "- Say which features pushed the podium probability UP and which pushed it DOWN, and by roughly how "
    "much (use the percentage-point numbers given).\n"
    "- Use only the features, values and facts in the context; do not invent any feature, value or fact.\n"
    "- A contribution shows what the model RELIES on, not what causes a podium. Never say a feature "
    "causes, leads to, guarantees or makes a podium; use wording like 'the model weighs', "
    "'pushed the estimate up'.\n"
    "- If a value is marked default, say it is an assumed value.\n"
    "- You may mention one or two supporting graph facts, if given, as context only.\n"
    "- Do not mention SHAP, LIME, log-odds or other technical terms.")


def _fmt_val(f: str, v) -> str:
    if v is None or v != v:
        return "missing"
    if f.endswith("_rate"):
        return f"{100 * v:.0f}%"
    return f"{v:g}"


def explain_messages(p: Prediction, values: dict, source: dict, who: str, facts: list[Retrieval],
                     actual: str | None = None) -> list[dict]:
    lines = [f"Driver and race: {who}",
             f"Model: {p.model_name}; decision threshold {p.threshold:.2f}",
             f"Predicted podium probability: {100 * p.probability:.1f}% -> class: {p.predicted_class}",
             "Feature values (source in brackets):"]
    lines += [f"- {FEATURE_NAMES[f]}: {_fmt_val(f, v)} [{source.get(f, 'computed')}]" for f, v in values.items()]
    lines.append("Features that pushed the probability UP (approx. percentage points):")
    lines += [f"- {FEATURE_NAMES[c.feature]} = {_fmt_val(c.feature, c.value)}: +{abs(c.prob_points):.1f} pp"
              for c in p.top_positive] or ["- none"]
    lines.append("Features that pushed the probability DOWN (approx. percentage points):")
    lines += [f"- {FEATURE_NAMES[c.feature]} = {_fmt_val(c.feature, c.value)}: -{abs(c.prob_points):.1f} pp"
              for c in p.top_negative] or ["- none"]
    lines.append("Across all races, the model relies most on (Milestone 1 global importance): "
                 + ", ".join(FEATURE_NAMES[f] for f, _ in p.global_shap[:5]))
    if facts:
        lines.append("Supporting knowledge-graph facts (races strictly before this one):")
        lines += [f"- {r.fallback_text}" for r in facts]
    msgs = [{"role": "system", "content": EXPLAIN_PERSONA},
            {"role": "user", "content": "### Context\n" + "\n".join(lines) + "\n\n### Task\n" + EXPLAIN_TASK}]
    return msgs


def explanation_fallback(p: Prediction) -> str:
    up = ", ".join(f"{FEATURE_NAMES[c.feature]} (+{abs(c.prob_points):.1f} pp)" for c in p.top_positive[:3])
    down = ", ".join(f"{FEATURE_NAMES[c.feature]} (-{abs(c.prob_points):.1f} pp)" for c in p.top_negative[:3])
    return (f"The model estimates a {100 * p.probability:.1f}% podium probability ({p.predicted_class}, "
            f"threshold {100 * p.threshold:.0f}%). Pushed up: {up or 'none'}. Pushed down: {down or 'none'}. "
            "These show what the model relies on, not causes.")
