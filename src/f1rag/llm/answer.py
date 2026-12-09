"""
answer.py - turn retrieved rows (or a prediction) into sentences with one or more models.
On any failure the answer is ok=False: the UI shows only "API connection error" and the
deterministic reading of the rows (Retrieval.fallback_text), so the user still sees the facts.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

from f1rag.contracts import Entities, LLMAnswer, Prediction, Retrieval

from .prompts import (DEFAULT_TASK, answer_messages, explain_messages, explanation_fallback,
                      render)
from .providers import LLMError, chat


def _one(model_id: str, messages: list[dict], fallback: str, use_cache: bool, max_tokens: int) -> LLMAnswer:
    prompt = render(messages)
    try:
        r = chat(model_id, messages, max_tokens=max_tokens, use_cache=use_cache)
        return LLMAnswer(model_id, True, r.text, prompt, round(r.latency_s, 2), r.tokens_in, r.tokens_out,
                         r.tokens_estimated)
    except LLMError as e:
        a = LLMAnswer(model_id, False, fallback, prompt, 0.0, 0, 0, True)
        a.error = str(e)                      # for the log only; the UI never shows it
        return a


def answer(question: str, intent: str, metric: str | None, ent: Entities, r: Retrieval,
           model_ids: list[str], few_shot: bool = True, task_version: str = DEFAULT_TASK,
           use_cache: bool = False) -> list[LLMAnswer]:
    msgs = answer_messages(question, intent, metric, ent, r, few_shot, task_version)
    with ThreadPoolExecutor(max_workers=max(1, len(model_ids))) as ex:
        futs = [ex.submit(_one, m, msgs, r.fallback_text, use_cache, 700) for m in model_ids]
        return [f.result() for f in futs]


def explain(p: Prediction, values: dict, source: dict, who: str, facts: list[Retrieval], model_id: str,
            use_cache: bool = False) -> LLMAnswer:
    msgs = explain_messages(p, values, source, who, facts)
    return _one(model_id, msgs, explanation_fallback(p), use_cache, 900)
