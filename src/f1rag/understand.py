"""
understand.py - Member 1's PUBLIC API (what Karim's pipeline calls).

    intent, metric = classify_intent(message, cached_intent)          # 1.a
    res = extract_entities(message, cached_entities, intent.intent.is_followup)   # 1.b
    # Karim: merge res.entities into the session cache (replace only the named slots)
    # next turn, if a clarification is pending:  choice = reply_to_clarification(msg, pending)
    ask = check_required(intent.label, metric, merged_entities)       # missing slot -> ask

Everything is deterministic and explainable; nothing here calls an LLM or touches Cypher.
"""
from __future__ import annotations

from dataclasses import dataclass

from f1rag.contracts import IntentResult
from f1rag.entities.extractor import Mentions, extract_mentions
from f1rag.entities.normalize import strip_accents
from f1rag.entities.resolver import (Resolution, answer_clarification, check_required,  # noqa: F401
                                     resolve)
from f1rag.intents.followup import is_followup
from f1rag.intents.rules import LAST_SEASON, METRIC_PATTERNS, W, classify_rules

# Which classifier is deployed. PROVISIONAL: decided in Phase 5 from the confusion matrices
# on eval/intent_set.csv, and justified in the report.
DEPLOYED = "rules"


@dataclass
class IntentDecision:
    intent: IntentResult
    metric: str | None
    evidence: list[str]


def _explicit_metric(intent: str, text: str) -> str | None:
    for metric, pat in METRIC_PATTERNS.get(intent, []):
        if pat.search(text):
            return metric
    return None


def classify_intent(message: str, cached_intent: str | None = None, cached_metric: str | None = None,
                    method: str | None = None, mentions: Mentions | None = None) -> IntentDecision:
    method = method or DEPLOYED
    m = mentions or extract_mentions(message)
    text = strip_accents(message).lower()
    oos_rule = bool(W["non_f1"].search(text)) or any(y > LAST_SEASON for y in m.years)

    if method == "embedding":
        from f1rag.intents.embed import classify_embedding
        r = classify_embedding(message, m)
        ir, metric, evidence = r.to_intent_result(), r.metric, [r.reason, f"nearest: {r.nearest_example}"]
    else:
        r = classify_rules(message, m)
        ir, metric = r.to_intent_result(), r.metric
        evidence = r.evidence.get(r.label, []) if r.label else ["no rule fired strongly enough"]

    # Follow-up check uses the RULES' judgement of "does this name a new question?" for every
    # method. The embedding model always finds SOME nearest intent, so a bare "2022?" looked like a
    # new question to it (first laptop eval: embedding follow-ups 2/6). Rules only fire on real
    # question wording, which is exactly the brief's test: "a follow-up that does not name a new
    # intent keeps the cached intent".
    rules_view = ir if method != "embedding" else classify_rules(message, m).to_intent_result()
    # The weak OOS signal "no F1 words and no F1 entity" must not block a follow-up: "and his average
    # finish that year?" has no F1 words by design (bug found by the external AI test questions).
    new_label = None if (rules_view.label == "out_of_scope" and not oos_rule) else rules_view.label
    if is_followup(message, m, cached_intent, new_label, oos_rule):
        metric = _explicit_metric(cached_intent, text) or cached_metric
        ir = IntentResult(label=cached_intent, score=1.0, second_label=ir.label,
                          second_score=ir.score, method="followup_cache",
                          needs_rephrase=False, is_followup=True)
        evidence = [f"follow-up: no new question, keeps cached intent '{cached_intent}'"
                    + (f" (metric now '{metric}')" if metric and metric != cached_metric else "")]
    return IntentDecision(ir, metric, evidence)


def extract_entities(message: str, context=None, followup: bool = False,
                     mentions: Mentions | None = None) -> Resolution:
    """`context` (the session cache) helps disambiguate ONLY for a follow-up: "What about
    Verstappen?" after a 1996 question -> Jos. A NEW question ("How many wins did Schumacher get?")
    must not inherit a stale season from the previous topic -> it asks instead."""
    return resolve(message, mentions or extract_mentions(message), context if followup else None)


def reply_to_clarification(reply: str, pending):
    """Answer to a pending clarifying question -> the chosen option, or None.
    None when the reply is itself a NEW question ("when was the last time Ayrton Senna won a race"
    after "Which Senna?"): handle it as a new message so its own intent and metric are used.
    Short answers ("Ayrton", "the first one", "2019") have no question wording of their own."""
    label = classify_rules(reply).to_intent_result().label
    if label not in (None, "out_of_scope"):        # a bare "Michael" looks OOS to the rules: still an answer
        return None
    return answer_clarification(reply, pending)
