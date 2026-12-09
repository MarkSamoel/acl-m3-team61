# Handoff: Member 1 → team repo (Phase 6)

## Move into the repo (branch `feature/intent-entities` → PR into `Milestone3`)
Copy these into the repo root. The layout is identical, so nothing needs renaming:
```
src/f1rag/understand.py
src/f1rag/intents/      (labels.py rules.py embed.py examples.yaml followup.py embed_config.json)
src/f1rag/entities/     (normalize.py aliases.py extractor.py resolver.py)
eval/intent_set.csv  eval/intent_set_teammates.csv  eval/dev_questions.csv  eval/run_intent_eval.py
eval/results/           (CSV, PNG, JSON, errors_intent_entity.md)
tests/test_entities.py test_rules.py test_embed.py test_phase4.py test_intent_set.py
scripts/tune_embed.py scripts/try_it.py
report/03_intent_entities.md   → report/sections/
```
Do **not** copy `contracts.py` (the repo already has it; it's the same file), `data/`, `.venv/` or `.cache/`.
Add to the repo `requirements.txt`: `sentence-transformers rapidfuzz pyyaml`.
The data path: `aliases.py` reads `$F1_DATA_DIR`, else `<repo>/data/raw` (drivers, constructors, circuits, races, results CSVs).

## For Karim (pipeline / session): 4 calls
```python
from f1rag.understand import classify_intent, extract_entities, check_required
from f1rag.understand import reply_to_clarification

d   = classify_intent(msg, cache.intent, cache.metric)        # IntentDecision
if d.intent.label == "out_of_scope": refuse (no trace, keep the cache)
if d.intent.needs_rephrase:          ask to rephrase
res = extract_entities(msg, cache.entities, d.intent.is_followup)   # Resolution
if res.clarification: ask res.clarification.question; store it as pending
merged = merge(cache.entities, res.entities)    # replace only the slots the message names
ask = check_required(d.intent.label, d.metric, merged)        # missing slot -> ask
# next turn, if a clarification is pending:
choice = reply_to_clarification(msg, pending)  # DriverRef / ConstructorRef / CircuitRef / year,
# or None -> the reply is not an answer (or is a full new question): handle it as a new message
```
Show in the trace: `d.evidence`, `res.notes` (e.g. "assumed Lewis Hamilton…"), `d.intent.method`, `score`, `second_label`.
`tests/test_phase4.py::Conversation` is a working reference for the merge rule.

## For Mark (templates)
- Confirm the metric strings in `src/f1rag/intents/labels.py` (`METRICS`); your registry keys are `(intent, metric)`.
- `eval/results/errors_intent_entity.md`: intent and entity failures for the error analysis.
