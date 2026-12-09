# Member 1: Phase Log

| Phase | Status | Check |
|---|---|---|
| 0 Setup + contract | ✅ 4 Dec | 12 intents, 4 metrics each, required slots (`labels.py`). **Mark must confirm the metric strings.** |
| 1 Alias tables + extractor | ✅ 4 Dec | `pytest -q` → 45 passed |
| 2 Rule-based classifier | ✅ 4 Dec | dev 38/38, stress 22/22 (15/22 before fixes); `pytest -q` → 109 passed |
| 3 Embedding classifier + τ/δ | ✅ masking: dev 23 → **51/60**, τ=0.20 δ=0.02 | τ/δ saved |
| 4 Follow-ups, OOS rule, resolver | ✅ 4 Dec | `pytest -q` → 150 passed (33 Phase 4 checks) |
| 5 Labelled set + eval + PR | ✅ rules **78.3 %** (1 wrong) vs embedding **75.0 %** (8 wrong) → **deploy rules**; teammates' 20 pending | 2 confusion matrices |
| 6 Integration | 🟡 `HANDOFF.md` ready; wiring with Karim Tue 8 | 4-call API documented |
| 7 Improve + report + Rater 1 | 🟡 report draft + errors file ✅; laptop numbers pending | `report/03_intent_entities.md` |
| 8 Rehearse | 🟡 TA answers in `REVIEW.md` §5 | |

## Setup (4 Dec, 18:20)
- `setup.bat` + `run.bat` replace the manual venv steps. A first attempt failed because `py -3.12` found no Python 3.12, and a uv-made venv has no `pip`. The setup now uses `uv pip` when uv exists, otherwise any Python 3.10–3.13, and keeps `.venv`/`.cache` inside the project folder.

## Phase 1: what was built and the decisions taken
- Aliases come only from the CSVs the KG was built from, plus small hand lists (team nicknames such as "redbull" and "mercedes amg", circuit names such as Interlagos/São Paulo and Barcelona → Catalunya, a few driver nicknames such as Checo and Kimi, and country → GP name such as "Germany GP").
- **Ambiguity is kept, never guessed.** Found in the real data:
  - "Schumacher" → Michael, Ralf, Mick
  - **"MSC" → Michael AND Mick** (they share the code)
  - "Verstappen" → Jos, Max
  - **"Hamilton" → Lewis AND Duncan Hamilton (1950s)**
  - "Hill" → Damon, Graham, Phil
- Cross-type collisions (the same word names a team and a driver) → **the most recently active reading wins**, and the other is kept in `Mention.also` for the trace. Williams = team (raced 2024), not Jonathan Williams (1967). Hill = the drivers (to 1999), not the Hill team (1975).
- Longest match first: "Red Bull Ring" is the circuit, "Red Bull" is the team.
- Common words only match when capitalised ("Hill" yes, "uphill" no; "HAM" yes, "ham" no). The word "driver" never matches (there was a driver surnamed Driver).
- Years: ranges ("between 2014 and 2021", "2014-2021", "from 2020 to 2021"), "before 2020", "since/after", a single season. Grid/quali for predictions: "starting P3", "qualified 2nd", "from pole".

## Open items for Phase 4 (resolver)
1. **Dominance rule for "Hamilton"**: asking "Lewis or Duncan?" on every Hamilton question would be absurd, but the brief says to ask when a name matches more than one driver. Proposed rule: first filter candidates by the season or race in context (2021 → only Mick for "Schumacher"); otherwise, if one candidate has ≥ 10× the starts of every other (Lewis ~356 vs Duncan ~5), resolve it and **say so in the trace**; else ask. Schumacher and Verstappen still ask. Write this up in the report as a design decision.
2. Known edge case: "Max points in 2021…" at the start of a sentence reads "Max" as Verstappen. Keep it as an error-analysis example, or block "Max" when it's followed by a metric word.
3. Typos (rapidfuzz) are not handled yet: "Hamiltn" currently matches nothing.

## Phase 2: rule-based classifier (`intents/rules.py`)
- Each intent collects points from keyword/paraphrase patterns **plus entity shape** (two drivers → h2h; race + "won" → race result; one driver + circuit → circuit record; constructor + season → constructor performance…). The highest total wins, then the metric comes from that intent's metric patterns (with a default).
- **Rephrase, not guess:** best < 3 points, or best − second < 1 point → `needs_rephrase`.
- **OOS by rule evidence only:** non-F1 or not-in-graph words (weather, salary, lap times, sprint, tyres…), a season after 2024, or no F1 vocabulary and no F1 entity. "What's the weather in Monza?" is OOS even though it names a circuit.
- Every decision carries `evidence` (e.g. `+4 one driver + circuit`), useful for the trace and for explaining it to the TA.
- **Stress test before/after (keep for the report):** 15/22 → 22/22 after 5 fixes:
  1. "Prost" (driver and team) → context words decide ("his career" → driver, "their car" → team) before the recency rule
  2. "results" plural
  3. "tell me about / what country / track" for circuit info
  4. ordinal words ("starts third") + "started first / front row" for qualifying and prediction
  5. "topped the standings" for season history
- Caution: dev and stress questions were used for tuning. The honest number is Phase 5's unseen labelled set.

## Phase 3: embedding classifier (`intents/embed.py`, `intents/examples.yaml`)
- 98 training phrasings (8–10 per intent, OOS included), worded differently from the dev questions. They're embedded **once** with `all-MiniLM-L6-v2` and cached in `.cache/`.
- An intent's score is its best-matching example (cosine). **best < τ, or best − second < δ → rephrase.**
- **OOS never by similarity alone:** a rule fires (non-F1, not in graph, season > 2024), **or** the OOS examples are closest AND the message has no F1 entity or vocabulary. An F1 question that lands near OOS → ask to rephrase, never refuse.
- τ/δ are tuned on `eval/dev_questions.csv` only. Objective: correct − 1.5 × wrong guesses, because a wrong route gives a wrong answer while a rephrase costs only a turn.
- Every result carries its `reason` and the nearest example (for the trace and the TA).
- The real model is blocked by the network in Claude's workspace, so the logic is tested with a stand-in TF-IDF encoder (`tests/test_embed.py`), and the real-model test runs on the laptop.
- **To do on the laptop:** `python scripts/tune_embed.py`, then copy the printed τ/δ and dev accuracy here.

### Phase 3, laptop run 1 (4 Dec 18:30): a before/after for the report
- Setup OK (uv, Python 3.12.14, 62 packages incl. torch 2.15, sentence-transformers 6.3). 116/117 tests passed.
- **Embedding dev accuracy 23/60** (τ = 0.575, δ = 0.075; 2 wrong, 35 rephrase) vs **rules 60/60** on the same dev questions.
- The real-model test failed: "Who won the 2019 German Grand Prix?" → `pit_stops`, because its nearest example was a pit-stop question that also said "2019 … Grand Prix". **Diagnosis: the raw sentence embedding matches the names and years, not the question shape.**
- **Fix, entity masking** (`embed.mask`): the entities and years Phase 1 found become placeholders in the examples and in the message: "Who won the 2019 German Grand Prix?" → "who won the year race". With the stand-in encoder this moved tuned dev accuracy 26 → 33/60. **Real numbers: rerun `.\run.bat tune` and record them here (= the "after").**

## Phase 4: follow-ups, clarifications, typos, missing slots
**Public API for Karim: `src/f1rag/understand.py`**
```python
d   = classify_intent(msg, cached_intent, cached_metric)          # IntentDecision(intent, metric, evidence)
res = extract_entities(msg, cached_entities, d.intent.is_followup) # Resolution(entities, clarification, notes)
# Karim: merge res.entities into the cache (replace only the slots the message names)
ask = check_required(d.intent.label, d.metric, merged_entities)    # missing slot -> Clarification
choice = answer_clarification(next_msg, pending_clarification)     # "Michael" / "the first one" / "2019"
```
- **Follow-ups** (`intents/followup.py`): a cached intent exists, the message is not OOS by rule, it starts with a cue ("and", "what about", "same for"…) or is short and names a slot, and no new confident intent was found → keep the cached intent. A follow-up can change only the metric ("and wins?"). Passes the brief's chain: "And in 2020?", "What about Norris?", "2021?", "…he…2019?". **An OOS turn does not clear the cache.**
- **Ambiguity** (`entities/resolver.py`), in order:
  1. Season context: "Schumacher in 2021" → Mick, with a note.
  2. Dominance at ≥ 10× starts: "Hamilton" → Lewis (356 vs Duncan 5), with a note in the trace.
  3. Otherwise ask, listing the candidates with their seasons. This covers Schumacher, Verstappen, Rosberg, Senna, Hill, Villeneuve…
- **Cached season only for follow-ups:** a NEW question ("How many wins did Schumacher get?") does not inherit a stale season → it asks. A bug found with the demo, fixed and tested.
- **Typos** (rapidfuzz): ≥ 88 % → accepted with a note ("Hamiltn" → Hamilton). 75–88 % (65 % when the candidates are limited to the question's season) → "Did you mean …?". "Leklerk in 2022" → *Did you mean Charles Leclerc?* (before the season filter it suggested 1960s driver de Klerk).
- **Missing slots** (`check_required`, run after the merge) → one question per slot. Derivations that are not guesses: circuit + season → that race ("Quickest stop in Qatar 2023" → the 2023 Qatar GP); "changed teams in 2021" → 2020 → 2021.
- **Races:** no year → "Which year's German Grand Prix? (held 1951-2019)"; a race not held that year → says so and asks.
- Fixed: circuit refs that are driver surnames ("villeneuve", "rodriguez") no longer steal the driver.
- Demo: `.\run.bat try` now keeps a conversation (a stand-in for Karim's cache), so follow-ups and clarifications can be tried live. `reset` starts over.

## Phase 5: labelled TEST set and evaluation (first official run, 4 Dec 18:55)
- `eval/intent_set.csv`: **60 questions**, 4–6 per intent including 6 OOS and 6 follow-ups (with `history`), written by Amr in fan-style wording, none copied from `examples.yaml` or `dev_questions.csv` (guarded by `tests/test_intent_set.py`). Hard cases on purpose: "tyre stops", "Abu Dhabi race" with no "GP", "FIFA World Cup", "best restaurant in Monaco".
- `eval/intent_set_teammates.csv` + `eval/TEAMMATES_README.md`: **ask Loay and Karim for ~20 more** (written without seeing the rules), merged automatically by the script.
- `eval/run_intent_eval.py`: accuracy, wrong-intent vs rephrase, macro-F1, metric accuracy, OOS recall, false OOS, follow-up accuracy, ms/question, a confusion matrix PNG per method → `eval/results/`.
- **Rules, run 1 (official, not tuned on this set): accuracy 78.3 % (47/60)**, macro-F1 0.851, **wrong intent 1**, rephrase 12, metric accuracy 0.90, follow-ups 6/6, OOS recall 0.50, false OOS 1, ~11 ms/question.
  - Dev was 100 % → test 78 %: overfitting to the dev phrasings, which is exactly why the test set is separate.
  - The failures are SAFE: 12 of 13 are "please rephrase"; the only wrong route is "tyre stops" → OOS (the OOS word list has "tyre").
  - Weakest: season_history 2/5 ("swapped teams", "different drivers", "top of the points table"), OOS 3/6 (it asks to rephrase instead of refusing), race_result 4/6 ("chequered flag", "triumphed").
- **Embedding, run 1: run `.\run.bat python eval\run_intent_eval.py` on the laptop** (both methods), then choose `DEPLOYED` in `understand.py` from the two matrices.
- Rule for Phase 7: improvements may be motivated by these failures, but must be validated on the teammates' questions (still unseen). Report both numbers.

## Laptop run, 4 Dec 19:00 (`ffff.md`)
- `test`: 154 passed (the real-model test now passes, thanks to masking).
- `tune` after masking: **dev 51/60** (was 23/60), τ = 0.20, δ = 0.02.
- `eval`: **rules 78.3 %** (47/60, 1 wrong route, ~3 ms) vs **embedding 68.3 %** (41/60, **12 wrong routes**, ~369 ms, follow-ups 2/6) → **deployed = rules**.
- Fixes after this run, all motivated by the demo or bugs rather than by test answers:
  1. The follow-up check uses the rules' view for every method (embedding follow-ups were 2/6) → **rerun `eval`**.
  2. A follow-up must name no new question ("How many wins did Schumacher get?" is new).
  3. Metric `first_win` → **`first_last_win`** ("When did Hamilton last win?"). **Tell Mark.**
  4. `try` now prints plain English; `--details` shows scores and reasons; the demo understands replies to its questions ("Michael", "2019 please").
- Honesty note: I briefly added "lifetime" to the career words (from test miss A11) and removed it, because a fix copied from the test set would inflate the test score.

## Laptop run, 4 Dec 19:20
- `eval` after the follow-up fix: **embedding 75.0 %** (45/60, 8 wrong, follow-ups **6/6**, was 2/6), rules unchanged at 78.3 % → still **deploy rules**.
- Demo findings fixed (from `try`, not from test answers): "first name of Leclerc" is no longer a follow-up (a follow-up may only contain the slot, filler and metric words); "accident/collision" → out of scope.
- `run.bat` now sets `HF_HUB_OFFLINE=1` once the model is downloaded, so tests and eval skip the Hugging Face check (the 3-minute test run was mostly that).
- Tip: in `try`, press Enter on an empty line to exit before typing other commands.

## Outside test questions, 4 Dec 19:55
- 48 questions from two outside AIs (prompt with label definitions only; no rules, examples or test set) → `eval/intent_set_teammates.csv`, authors AI-1/AI-2, ids X01-X24 / Y01-Y24. AI-2's rows Y21/Y22 had a stray CSV column (fixed). Y10 "and in 2020?" duplicated a dev question → reworded "and for 2020?" (marked).
- Rules on 108: **76.9 %** (4 wrong) → bug fix → **77.8 %** (3 wrong); by author AI-1 79.2 %, AI-2 75.0 %, Amr 78.3 %.
- Bug fixed: the weak "no F1 words" OOS signal blocked pronoun follow-ups ("and his average finish that year?").
- `run_intent_eval.py` now prints and saves accuracy **by author**.
- Laptop run (20:50): **embedding on 108 = 75.9 %, 11 wrong routes**, follow-ups 71 % vs rules 77.8 %, 3 wrong → **deployed = rules (final)**.
