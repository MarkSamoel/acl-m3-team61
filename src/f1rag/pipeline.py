"""
pipeline.py - one chat turn end to end (brief Sections 1-3 + 5), with the session state.

  message
    -> pending clarification?  answer it (rewrite the original question with the choice) or drop it
    -> classify_intent (rules, deployed)            out_of_scope -> refusal, no trace, cache kept
                                                    needs_rephrase -> ask to rephrase, cache kept
    -> extract_entities                             ambiguous / typo -> clarifying question
    -> merge with the session cache                 follow-up: replace only the named slots
    -> check_required                               missing slot -> clarifying question
    -> podium_prediction?                           -> prediction view, fields pre-filled
    -> retrieve (Cypher template)                   no rows -> "no data", LLM not called
    -> answer with the two chosen models            failure -> "API connection error" + fallback
    -> log the turn (logs/turns.jsonl)
"""
from __future__ import annotations

import copy
import json
import re
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime

from rapidfuzz import fuzz

from f1rag.config import LOG_DIR
from f1rag.contracts import (API_ERROR, NO_DATA, OOS_REFUSAL, Clarification, Entities, IntentResult,
                             TurnResult)
from f1rag.intents.labels import METRICS, REQUIRED_SLOTS
from f1rag.understand import (check_required, classify_intent, extract_entities,
                              reply_to_clarification)

REPHRASE = ("I'm not sure which kind of question that is. Could you rephrase it? For example: "
            "\"How many wins did Hamilton have at Silverstone?\" or \"Who won the 2019 German Grand Prix?\"")
GRAPH_DOWN = "The knowledge graph is not reachable right now, so I can't answer from it."
YES = {"yes", "y", "yeah", "yep", "correct", "right", "exactly", "sure", "that one", "yes please"}


@dataclass
class Pending:
    clar: Clarification
    message: str                    # the question that triggered it
    intent: str | None
    metric: str | None
    entities: Entities              # merged entities so far (missing-slot case)


@dataclass
class Session:
    entities: Entities = field(default_factory=Entities)
    intent: str | None = None
    metric: str | None = None
    pending: Pending | None = None

    def cache_view(self) -> dict:
        e = self.entities
        return {"intent": self.intent, "metric": self.metric,
                "drivers": [d.name for d in e.drivers],
                "constructor": e.constructor.name if e.constructor else None,
                "circuit": e.circuit.name if e.circuit else None,
                "race": f"{e.race.year} {e.race.name}" if e.race else None,
                "season": e.season, "year_from": e.year_from, "year_to": e.year_to,
                "before_year": e.before_year}


@dataclass
class Turn(TurnResult):
    metric: str | None = None
    evidence: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    text: str = ""                                  # assistant text for non-QA routes
    cache: dict = field(default_factory=dict)       # cache AFTER this turn (shown in the UI)
    resolved_from: str | None = None                # original question when a clarification was answered
    latency_s: float = 0.0


# ------------------------------------------------------------------ cache merge
_SLOTS = ("constructor", "circuit", "race", "season", "before_year", "grid", "qualifying_position")


def _required(intent: str, metric: str | None) -> set[str]:
    key = ("podium_prediction", "") if intent == "podium_prediction" else (intent, metric or "")
    out = set()
    for s in REQUIRED_SLOTS.get(key, []):
        out |= set(s) if isinstance(s, tuple) else {s}
    return out


def update_cache(cache: Entities, new: Entities, intent: str | None = None) -> Entities:
    """The session cache: start from the cache and replace only the slots this message names
    (brief 1.b; Member 1's reference rule in tests/test_phase4.py)."""
    m = copy.deepcopy(cache)
    if new.drivers:
        if len(new.drivers) == 1 and len(m.drivers) == 2 and intent == "teammate_h2h":
            m.drivers = [new.drivers[0], m.drivers[1]]          # "What about Sainz?" swaps driver A
        else:
            m.drivers = list(new.drivers)
    for s in _SLOTS:
        if getattr(new, s) is not None:
            setattr(m, s, getattr(new, s))
    if new.year_from or new.year_to:
        m.year_from, m.year_to, m.season = new.year_from, new.year_to, None
    elif new.season is not None:
        m.year_from = m.year_to = None
    if new.race is None and new.season is not None and m.race is not None:
        m.race = None                                            # a new season invalidates the old race
    return m


def merge(cache: Entities, new: Entities, followup: bool, intent: str, metric: str | None) -> Entities:
    """Entities the template runs with.
    Follow-up: the updated cache (only the slots this message names are replaced).
    New question: this message's entities; from the cache only REQUIRED name slots the message
    does not give ("How many points did he score in 2019?" -> cached driver). Time slots
    (season / range) are never inherited by a new question: a missing one is asked for."""
    if followup:
        return update_cache(cache, new, intent)
    m = copy.deepcopy(new)
    need = _required(intent, metric)
    if "driver" in need and not m.drivers and cache.drivers:
        m.drivers = [cache.drivers[0]]
    if "driver2" in need and len(m.drivers) < 2:
        extra = [d for d in cache.drivers if d.driverId not in {x.driverId for x in m.drivers}]
        m.drivers = (m.drivers + extra)[:2]
    for slot in ("constructor", "circuit", "race"):
        if slot in need and getattr(m, slot) is None and getattr(cache, slot) is not None:
            setattr(m, slot, copy.deepcopy(getattr(cache, slot)))
    if "season" in need and m.season is None and not (m.year_from or m.year_to) and m.race:
        m.season = m.race.year
    return m


# ------------------------------------------------------------------ clarification replies
def _rewrite(p: Pending, reply: str) -> str | None:
    """Pending clarification + reply -> the original question rewritten with the answer,
    or None when the reply is not an answer (it is then handled as a new message)."""
    q, msg = p.clar.question, p.message
    if q.startswith("Did you mean "):                    # typo suggestion
        label = q[len("Did you mean "):].rstrip("?")
        if reply.strip().lower().rstrip("!.") not in YES:
            return None
        words = re.findall(r"[A-Za-zÀ-ÿ'-]+", msg)
        best = max(words, key=lambda w: fuzz.ratio(w.lower(), label.split()[-1].lower()), default=None)
        return msg.replace(best, label, 1) if best else None
    if p.clar.options:
        choice = reply_to_clarification(reply, p.clar)
        if choice is None:
            return None
        if isinstance(choice, int):                       # a year for "Which year's <GP>?"
            return re.sub(r"\?*\s*$", f" in {choice}?", msg)
        name = getattr(choice, "name", str(choice))
        m = re.match(r"Which (.+?) do you mean", q)
        word = m.group(1) if m else ""
        if word and word.lower() not in ("team", "circuit") and re.search(re.escape(word), msg, re.I):
            return re.sub(re.escape(word), name, msg, count=1, flags=re.I)
        return f"{msg.rstrip('?')} ({name})?"
    return None                                           # missing-slot question: handled by caller


_PRONOUN = re.compile(r"\b(he|him|his|she|her|they|them|their)\b", re.I)


def _resolve_pronoun(msg: str, cache: Entities) -> str | None:
    """'How many career wins does he have?' -> '... does Lando Norris have?' (cached driver)."""
    if not cache.drivers or not _PRONOUN.search(msg):
        return None
    name = cache.drivers[0].name
    return _PRONOUN.sub(lambda m: f"{name}'s" if m.group(1).lower() in ("his", "her", "their") else name,
                        msg, count=1)


# ------------------------------------------------------------------ the turn
def _log(turn: Turn, extra: dict) -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    r = turn.retrieval
    rec = {
        "time": datetime.now().isoformat(timespec="seconds"), "message": turn.message,
        "resolved_from": turn.resolved_from, "route": turn.route,
        "intent": turn.intent.label if turn.intent else None, "metric": turn.metric,
        "intent_method": turn.intent.method if turn.intent else None,
        "intent_score": turn.intent.score if turn.intent else None,
        "entities": asdict(turn.entities) if turn.entities else None,
        "clarification": turn.clarification.question if turn.clarification else None,
        "template": r.template_id if r else None, "cypher": r.cypher if r else None,
        "params": r.params if r else None, "results": r.rows if r else None,
        "answers": [{"model": a.model_id, "ok": a.ok, "answer": a.text, "prompt": a.prompt,
                     "latency_s": a.latency_s, "tokens_in": a.tokens_in, "tokens_out": a.tokens_out,
                     "tokens_estimated": a.tokens_estimated, "error": getattr(a, "error", None)}
                    for a in turn.answers],
        "text": turn.text, "cache_after": turn.cache, "turn_latency_s": turn.latency_s, **extra,
    }
    with open(LOG_DIR / "turns.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")


def handle(message: str, s: Session, model_ids: list[str], few_shot: bool = True,
           task_version: str | None = None, log: bool = True, call_llm: bool = True,
           use_cache: bool = False) -> Turn:
    t0 = time.time()
    resolved_from = None

    # 1) a pending clarification
    if s.pending is not None:
        p, s.pending = s.pending, None
        rewritten = _rewrite(p, message)
        if rewritten is not None:
            resolved_from, message_to_process = p.message, rewritten
        elif not p.clar.options and not p.clar.question.startswith("Did you mean"):
            # missing slot: the reply supplies it ("2021", "Monza") unless it is a new question
            d = classify_intent(message, p.intent, p.metric)
            if d.intent.label in (None, "out_of_scope") or d.intent.is_followup:
                res = extract_entities(message, p.entities, followup=True)
                if p.clar.slot == "race" and "grand prix" not in message.lower():
                    # "Which race?" -> "german" / "Italian.": try the reply as "<reply> grand prix" first
                    gp = extract_entities(f"{message.strip(' .?!')} grand prix", p.entities, followup=True)
                    if gp.clarification is None and gp.entities.race is not None:
                        res = gp
                if res.clarification is None and res.entities.named_slots():
                    s.intent, s.metric, s.entities = p.intent, p.metric, p.entities
                    turn = _continue(message, s, p.intent, p.metric, res.entities, True,
                                     classify_intent(p.message), res.notes, model_ids, few_shot,
                                     task_version, call_llm, use_cache)
                    turn.resolved_from = p.message
                    return _finish(turn, s, t0, log)
            message_to_process = message
        else:
            message_to_process = message
    else:
        message_to_process = message

    # 2) intent
    d = classify_intent(message_to_process, s.intent, s.metric)
    ir = d.intent
    if ir.label == "out_of_scope" and s.intent and any("no F1 vocabulary" in e for e in d.evidence):
        # "And who outqualified who?" has no F1 noun, so the weak OOS rule fires; but it names a
        # metric of the cached question type -> it is a metric-changing follow-up, not OOS.
        from f1rag.understand import _explicit_metric
        from f1rag.entities.normalize import strip_accents
        m2 = _explicit_metric(s.intent, strip_accents(message_to_process).lower())
        if m2:
            ir = IntentResult(s.intent, 1.0, "out_of_scope", ir.score, "followup_cache", False, True)
            d.metric = m2
            d.evidence = [f"follow-up: names metric '{m2}' of the cached intent '{s.intent}' "
                          "(overrides the weak 'no F1 vocabulary' out-of-scope rule)"]
            d.intent = ir
    if ir.label == "out_of_scope":
        turn = Turn(message, "oos", ir, None, metric=None, evidence=d.evidence, text=OOS_REFUSAL,
                    refusal_text=OOS_REFUSAL)
        return _finish(turn, s, t0, log)                  # cache untouched
    if ir.needs_rephrase or ir.label is None:
        typo = extract_entities(message_to_process).clarification
        if typo is not None and typo.question.startswith("Did you mean"):
            s.pending = Pending(typo, message_to_process, None, None, copy.deepcopy(s.entities))
            turn = Turn(message, "clarify", ir, None, clarification=typo, evidence=d.evidence,
                        text=typo.question)
            return _finish(turn, s, t0, log)
        named = _resolve_pronoun(message_to_process, s.entities)
        if named:
            d2 = classify_intent(named, s.intent, s.metric)
            if d2.intent.label not in (None, "out_of_scope") and not d2.intent.needs_rephrase:
                d, ir, message_to_process = d2, d2.intent, named
                d.evidence = [f"pronoun resolved from the cache: '{named}'"] + d.evidence
        if ir.needs_rephrase or ir.label is None:
            turn = Turn(message, "rephrase", ir, None, evidence=d.evidence, text=REPHRASE)
            return _finish(turn, s, t0, log)

    # 3) entities
    res = extract_entities(message_to_process, s.entities, ir.is_followup)
    if res.clarification:
        s.pending = Pending(res.clarification, message_to_process, ir.label, d.metric, copy.deepcopy(s.entities))
        turn = Turn(message, "clarify", ir, res.entities, clarification=res.clarification, metric=d.metric,
                    evidence=d.evidence, notes=res.notes, text=res.clarification.question)
        return _finish(turn, s, t0, log)
    turn = _continue(message, s, ir.label, d.metric, res.entities, ir.is_followup, d, res.notes,
                     model_ids, few_shot, task_version, call_llm, use_cache, intent_result=ir)
    turn.resolved_from = resolved_from
    return _finish(turn, s, t0, log)


def _continue(message, s: Session, intent, metric, new_ent, followup, decision, notes, model_ids,
              few_shot, task_version, call_llm, use_cache, intent_result=None) -> Turn:
    from f1rag.llm.answer import answer
    from f1rag.llm.prompts import DEFAULT_TASK
    from f1rag.retrieval.db import GraphUnavailable
    from f1rag.retrieval.retrieve import retrieve

    ir = intent_result or decision.intent
    if ir.label != intent:                                  # resumed missing-slot turn
        ir = copy.copy(ir)
        ir.label = intent
    metric = metric or (METRICS[intent][0] if METRICS.get(intent) else None)
    merged = merge(s.entities, new_ent, followup, intent, metric)
    ask = check_required(intent, metric, merged)
    if ask:
        s.pending = Pending(ask, message, intent, metric, merged)
        return Turn(message, "clarify", ir, merged, clarification=ask, metric=metric,
                    evidence=decision.evidence, notes=notes, text=ask.question)

    # the turn is answerable: the cache becomes exactly the entities this turn used, so the next
    # follow-up replaces only the slot it names (brief: "store the last identified entities")
    s.intent, s.metric, s.entities = intent, metric, copy.deepcopy(merged)

    if intent == "podium_prediction":
        from f1rag.prediction.features import build_features
        row, info = build_features(merged.drivers[0], merged.race,
                                   {"grid": merged.grid, "qualifying_position": merged.qualifying_position},
                                   merged.constructor.constructorId if merged.constructor else None)
        txt = (f"Opening the prediction view for {merged.drivers[0].name} at the {merged.race.year} "
               f"{merged.race.name}. Grey fields are defaults: edit anything, then press Predict.")
        t = Turn(message, "predict", ir, merged, prediction_prefill=row, metric=None,
                 evidence=decision.evidence, notes=notes + info["notes"], text=txt)
        t.prediction_info = info
        return t

    try:
        r = retrieve(intent, metric, merged)
    except GraphUnavailable:
        return Turn(message, "no_data", ir, merged, metric=metric, evidence=decision.evidence,
                    notes=notes, text=GRAPH_DOWN)
    if r.empty:
        return Turn(message, "no_data", ir, merged, retrieval=r, metric=metric, evidence=decision.evidence,
                    notes=notes, text=NO_DATA)
    answers = answer(message, intent, metric, merged, r, model_ids, few_shot,
                     task_version or DEFAULT_TASK, use_cache) if call_llm and model_ids else []
    return Turn(message, "qa", ir, merged, retrieval=r, answers=answers, metric=metric,
                evidence=decision.evidence, notes=notes, text=r.fallback_text)


def _finish(turn: Turn, s: Session, t0: float, log: bool) -> Turn:
    turn.cache = s.cache_view()
    turn.latency_s = round(time.time() - t0, 2)
    if log:
        _log(turn, {})
    return turn


__all__ = ["Session", "Turn", "handle", "merge", "API_ERROR"]
