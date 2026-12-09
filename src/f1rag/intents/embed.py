"""
embed.py - Phase 3: embedding-similarity intent classifier (brief §1.a, neural approach).

How it decides:
  0. ENTITY MASKING: names/years are replaced by placeholders (driver, team, circuit, race, year)
     in the examples and the message, so similarity reflects the question, not the names.
  1. The example phrasings in examples.yaml are embedded ONCE (cached to .cache/*.npy).
  2. A message is embedded and compared by cosine similarity with every example; an
     intent's score is its best-matching example.
  3. best < TAU (minimum score) or best - second < DELTA (margin) -> ask to rephrase.
  4. OUT OF SCOPE IS NEVER DECIDED BY SIMILARITY ALONE (brief): it needs rule evidence
     (non-F1 / not-in-graph wording, a season after 2024) OR the OOS examples winning while
     the message contains no F1 entity. Otherwise a near-OOS message -> rephrase.

Model: sentence-transformers/all-MiniLM-L6-v2 - small (~90 MB), runs on CPU, free, local and
deterministic, so every turn avoids an API call (latency, keys, rate limits, failures).
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np
import yaml

from f1rag.contracts import IntentResult
from f1rag.entities.extractor import Mentions, extract_mentions
from f1rag.entities.normalize import strip_accents, tokens

from .rules import LAST_SEASON, W, detect_metric

HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parents[2]
MODEL_NAME = os.environ.get("F1_EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
MASK_VERSION = "mask-v1"          # change when mask() changes, so the example cache is rebuilt
CONFIG = HERE / "embed_config.json"            # tuned TAU / DELTA live here (Phase 3 tuning)
CACHE_DIR = PROJECT_ROOT / ".cache"


def load_config() -> dict:
    if CONFIG.exists():
        return json.loads(CONFIG.read_text())
    return {"tau": 0.45, "delta": 0.03}         # safe defaults until tune_thresholds() runs


@dataclass
class EmbedResult:
    label: str | None
    metric: str | None
    best: str
    best_score: float
    second: str
    second_score: float
    needs_rephrase: bool
    reason: str
    nearest_example: str
    scores: dict[str, float] = field(default_factory=dict)

    def to_intent_result(self) -> IntentResult:
        return IntentResult(label=None if self.needs_rephrase else self.label,
                            score=round(self.best_score, 3), second_label=self.second,
                            second_score=round(self.second_score, 3), method="embedding",
                            needs_rephrase=self.needs_rephrase)


def mask(message: str, mentions: Mentions | None = None) -> str:
    """Entity masking: 'Who won the 2019 German Grand Prix?' -> 'who won the year race'.
    Without it the model matches NAMES and YEARS instead of the QUESTION SHAPE (first laptop run:
    the German GP question landed on a pit-stop example that also said '2019 ... Grand Prix').
    The same masking is applied to the examples and to every message."""
    m = mentions or extract_mentions(message)
    text = " " + " ".join(tokens(message)) + " "
    spans = [(r.text, "race") for r in m.races]
    spans += [(d.text, "driver") for d in m.drivers]
    spans += [(c.text, "team") for c in m.constructors]
    spans += [(c.text, "circuit") for c in m.circuits]
    for surface, tag in sorted(spans, key=lambda st: -len(st[0])):        # longest first
        text = text.replace(f" {surface} ", f" {tag} ")
    text = re.sub(r" (19[5-9]\d|20\d\d) ", " year ", text)
    text = re.sub(r" (19[5-9]\d|20\d\d) ", " year ", text)              # adjacent years
    return " ".join(text.split())


@lru_cache(maxsize=1)
def _model():
    from sentence_transformers import SentenceTransformer   # imported lazily (heavy)
    return SentenceTransformer(MODEL_NAME)


@lru_cache(maxsize=1)
def _examples() -> tuple[list[str], list[str], np.ndarray]:
    data = yaml.safe_load((HERE / "examples.yaml").read_text(encoding="utf-8"))
    labels = [lab for lab, phrases in data.items() for _ in phrases]
    texts = [p for phrases in data.values() for p in phrases]
    key = hashlib.sha1((MODEL_NAME + MASK_VERSION + "\n".join(texts)).encode()).hexdigest()[:12]
    cache = CACHE_DIR / f"examples_{key}.npy"
    if cache.exists():
        vecs = np.load(cache)
    else:                                          # embed ONCE (masked), then reuse
        vecs = _model().encode([mask(t) for t in texts], normalize_embeddings=True,
                               convert_to_numpy=True)
        CACHE_DIR.mkdir(exist_ok=True)
        np.save(cache, vecs)
    return labels, texts, vecs


def similarities(message: str, mentions: Mentions | None = None) -> tuple[dict[str, float], dict[str, str]]:
    labels, texts, vecs = _examples()
    q = _model().encode([mask(message, mentions)], normalize_embeddings=True, convert_to_numpy=True)[0]
    sims = vecs @ q                                # cosine (vectors are normalised)
    best_per: dict[str, float] = {}
    nearest: dict[str, str] = {}
    for lab, txt, s in zip(labels, texts, sims):
        if s > best_per.get(lab, -1.0):
            best_per[lab], nearest[lab] = float(s), txt
    return best_per, nearest


def classify_embedding(message: str, mentions: Mentions | None = None,
                       tau: float | None = None, delta: float | None = None,
                       sims: tuple[dict, dict] | None = None) -> EmbedResult:
    cfg = load_config()
    tau = cfg["tau"] if tau is None else tau
    delta = cfg["delta"] if delta is None else delta
    m = mentions or extract_mentions(message)
    text = strip_accents(message).lower()

    scores, nearest = sims or similarities(message, m)
    ranked = sorted(scores.items(), key=lambda kv: -kv[1])
    (best, bs), (second, ss) = ranked[0], ranked[1]

    # --- OOS: rule evidence first (allowed to decide), similarity never decides alone
    oos_rule = bool(W["non_f1"].search(text)) or any(y > LAST_SEASON for y in m.years)
    if oos_rule:
        return EmbedResult("out_of_scope", None, best, bs, second, ss, False,
                           "OOS rule evidence (non-F1 / not in graph / future season)",
                           nearest[best], scores)
    if best == "out_of_scope":
        if not m.has_f1_entity and not W["f1"].search(text):
            return EmbedResult("out_of_scope", None, best, bs, second, ss, False,
                               "OOS examples closest AND no F1 entity or vocabulary",
                               nearest[best], scores)
        return EmbedResult(None, None, best, bs, second, ss, True,
                           "closest to OOS but the message has F1 content -> ask, don't refuse",
                           nearest[best], scores)

    if bs < tau:
        return EmbedResult(None, None, best, bs, second, ss, True,
                           f"best score {bs:.2f} < tau {tau}", nearest[best], scores)
    if bs - ss < delta:
        return EmbedResult(None, None, best, bs, second, ss, True,
                           f"margin {bs - ss:.3f} < delta {delta} ({best} vs {second})",
                           nearest[best], scores)
    return EmbedResult(best, detect_metric(best, text), best, bs, second, ss, False,
                       "nearest intent above tau with enough margin", nearest[best], scores)


# ---------------------------------------------------------------------------- tuning
def tune_thresholds(dev: list[tuple[str, str | None]],
                    taus=np.arange(0.20, 0.71, 0.025), deltas=np.arange(0.0, 0.101, 0.005),
                    wrong_penalty: float = 1.5) -> dict:
    """Grid-search TAU/DELTA on DEV questions only (never on eval/intent_set.csv).
    dev = [(question, label or None for 'should rephrase')].
    Objective = correct - wrong_penalty * wrong_guesses  (asking to rephrase costs 0 but earns 0,
    a confident wrong label costs more, because a wrong route gives a wrong answer)."""
    cached = []
    for q, lab in dev:
        m = extract_mentions(q)
        cached.append((q, lab, m, similarities(q, m)))
    best = None
    for tau in taus:
        for delta in deltas:
            correct = wrong = rephrase = 0
            for q, lab, m, sim in cached:
                r = classify_embedding(q, m, float(tau), float(delta), sims=sim)
                got = None if r.needs_rephrase else r.label
                if got == lab:
                    correct += 1
                elif got is None:
                    rephrase += 1
                else:
                    wrong += 1
            obj = correct - wrong_penalty * wrong
            cand = (obj, correct, -wrong, float(tau), float(delta), rephrase)
            if best is None or cand[:3] > best[:3]:
                best = cand
    obj, correct, neg_wrong, tau, delta, rephrase = best
    result = {"tau": round(tau, 3), "delta": round(delta, 3), "dev_correct": correct,
              "dev_wrong": -neg_wrong, "dev_rephrase": rephrase, "dev_n": len(dev),
              "model": MODEL_NAME, "wrong_penalty": wrong_penalty}
    CONFIG.write_text(json.dumps(result, indent=2))
    return result
