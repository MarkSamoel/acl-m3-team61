# Member 1: Review Guide (read this first)

**Part:** intent classification + entity extraction (brief §1.a and the extraction part of §1.b). **Owner:** Amr.
**Folder:** `E:\El Gam3a\Semester 9\ACL 9TH\M3\Member1_Intent_Entities`

## 1. What is installed, and where
Everything lives inside this folder; nothing is installed system-wide.
| Item | Where | Why |
|---|---|---|
| Python 3.12.14 environment | `.venv\` | Made by `setup.bat` through uv |
| 62 packages: torch 2.15 (CPU), sentence-transformers 6.3, transformers, scikit-learn, pandas, matplotlib, rapidfuzz, pyyaml, pytest | `.venv\Lib\site-packages` | Embeddings, typo matching, confusion matrix, tests |
| Embedding model `all-MiniLM-L6-v2` (~90 MB) | `.cache\hf\` | The neural intent classifier |
| Cached example embeddings | `.cache\examples_*.npy` | Examples are embedded once, then reused |
| F1 CSVs (drivers, constructors, circuits, races, results) | `data\raw\` | Alias tables, so IDs match the KG |

## 2. What to run, and why
| Command | What it does | When |
|---|---|---|
| `.\setup.bat` | Creates `.venv`, installs packages, downloads the model, runs the tests | Once (or after deleting `.venv`) |
| `.\run.bat test` | Runs all automated checks (153+) | After any change |
| `.\run.bat try` | Interactive chat in plain English: what it understood, names found, its reply, memory | To see and demo it |
| `.\run.bat try --details` | Same + scores, rule evidence, embedding's view | To explain a decision |
| `.\run.bat tune` | Tunes τ/δ for the embedding classifier on DEV questions | After changing examples or masking |
| `.\run.bat eval` | Scores both classifiers on the 60-question TEST set, saves the confusion matrices | For the report numbers |
| `.\run.bat all` | test → tune → eval, in order | One command for everything |

## 3. Phase by phase
**Phase 0: contract and labels.** `labels.py`: 12 intents (10 question types, `podium_prediction`, `out_of_scope`), 4 metrics per question type (= 4 *different* questions), and the slots each one needs. `contracts.py` is the shared team interface.

**Phase 1: entities** (`entities/normalize.py`, `aliases.py`, `extractor.py`). Finds drivers, teams, circuits, races (GP + year), seasons, ranges, "before 2020", and grid/qualifying for predictions, and maps each to its **graph ID**. Built from the same CSVs as the KG. Keeps every candidate when a name is ambiguous (Schumacher → 3). Longest match first. Common words only match when capitalised.

**Phase 2: rule-based classifier** (`intents/rules.py`). Points from wording plus entity shape → best intent, then the metric. Too few points or too close → rephrase. Every decision has written evidence. OOS only from rule evidence.

**Phase 3: embedding classifier** (`intents/embed.py`, `examples.yaml`). Masks the entities, embeds the message, finds the nearest intent's examples. τ (minimum score) and δ (margin) → rephrase. OOS never by similarity alone. τ/δ are tuned on dev questions (`scripts/tune_embed.py`).

**Phase 4: conversation handling** (`intents/followup.py`, `entities/resolver.py`, `understand.py`). Follow-ups keep the cached intent. Ambiguity: season filter → dominance (≥ 10× starts) → ask. Typo matching. Missing slot → one question. Clarification replies are understood. `understand.py` is the 4-function API Karim calls.

**Phase 5: test set and evaluation** (`eval/intent_set.csv`, `eval/run_intent_eval.py`). 60 unseen questions (+ teammates' ~20). Accuracy, wrong routes vs rephrases, macro-F1, OOS, follow-ups, a confusion matrix PNG per method. **On all 108 questions (60 Amr + 48 from two outside AIs): rules 77.8 % (3 wrong routes, ~2 ms) vs embedding 75.9 % (11 wrong routes) → deployed = rules.**

**Phase 6: handoff** (`HANDOFF.md`). Which files move into the repo, and the exact calls for Karim and Mark.

**Phase 7: improvement and report** (`report/03_intent_entities.md`, `eval/results/errors_intent_entity.md`). The report section draft; before/after stories; failures sent to Mark for the error analysis.

**Phase 8: rehearsal.** Section 5 below.

## 4. The tests (what each file proves)
| File | Proves |
|---|---|
| `test_entities.py` | Names → correct IDs; ambiguity kept; common words not matched; races, years, ranges; the brief's examples |
| `test_rules.py` | Rules on dev + stress questions; evidence present; Prost driver vs team; ordinal words; OOS needs a rule |
| `test_embed.py` | Masking; examples cached once; τ and δ force rephrase; OOS never by similarity alone; tuning writes config; real model (laptop only) |
| `test_phase4.py` | The brief's follow-up chain; OOS keeps the cache; Schumacher / Hamilton / Verstappen; typos; missing slots; clarification replies |
| `test_intent_set.py` | The test set is ≥ 50, ≥ 4 per intent, valid labels, not copied from the examples |

## 5. TA questions: short answers
- **Why two classifiers?** The brief requires it. Rules are precise and explainable but brittle to new wording; embeddings generalise to paraphrases. We compare both on the same set.
- **Why embeddings and not an LLM classifier?** Local, free, deterministic, ~ms per message, no API key or failure on every turn.
- **What are τ and δ?** The minimum similarity and the minimum gap to the second intent. Below either → ask to rephrase instead of guessing. Tuned on dev only.
- **Why masking?** Without it the model matched names and years ("2019 … Grand Prix") instead of the question: 23/60 on dev.
- **How is OOS decided?** Only with rule evidence (non-F1 or not-in-graph words, a season after 2024), or the OOS examples are closest AND there's no F1 entity. Never similarity alone.
- **Follow-up?** No new question + names a slot or starts with "and / what about" → keep the cached intent; Karim's cache replaces only that slot.
- **"Schumacher"?** Season filter → dominance → ask, listing Michael, Ralf and Mick with their years.
- **Why is "Hamilton" not asked?** Lewis has 356 starts vs Duncan's 5 (≥ 10×). We resolve it and say so in the trace.
- **Why 78 % on test vs 100 % on dev?** The rules fit their dev phrasings; the test set is unseen. 12 of 13 errors are safe rephrases.
- **Full path, "How many wins did Hamilton have at Silverstone before 2020?"** Entities: driver 1, circuit 9, before 2020 → rules: `driver_circuit_record`, metric `wins` → Mark's template runs with `$driverId=1, $circuitId=9, $before` → rows → Loay's LLM writes the sentence → Karim's UI shows the answer + trace + cache.

## 6. Still open
1. Done: all report numbers are measured on the laptop.
2. Optional: real teammates' questions (`Teammate_Test_Questions.zip`) → add to `eval/intent_set_teammates.csv` → `.\run.bat eval`.
3. Mark confirms the metric strings (note: `first_win` is now `first_last_win`); the PR into `Milestone3` by **Mon 7 Dec 23:59**.
4. Fill Rater 1 in Loay's rater sheet (Wed).
