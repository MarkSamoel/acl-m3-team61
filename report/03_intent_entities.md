# 3. Intent Classification and Entity Extraction (Member 1: Amr Elkotit)

> Final draft, 4 Dec 20:50. All numbers measured on the laptop.

## 3.1 Role in the pipeline
Every message passes through this stage first. It turns free text into a structured request, **(intent, metric, entity IDs)**, which selects one parameterised Cypher template and fills its parameters. The LLM never writes Cypher, so this deterministic step is what routes a question. It is also a security boundary: only integer IDs and years leave this stage, never user text.

## 3.2 Intent set
12 intents: 10 question types, `podium_prediction` and `out_of_scope`. Each question type has **4 metrics**, i.e. 4 *different* questions rather than paraphrases (e.g. `driver_circuit_record`: wins / podiums / starts / avg_finish). Required slots per (intent, metric) are listed in `labels.py`.

## 3.3 Approach 1: rule-based classifier
Each intent collects points from keyword and paraphrase patterns **and** from the *shape* of the extracted entities: two drivers → head-to-head; a race + "won" → race result; one driver + a circuit → circuit record; a constructor + a season → constructor performance. The highest total wins; the metric is then chosen from that intent's metric patterns. **Below 3 points, or a margin under 1 point → ask the user to rephrase.** Every decision carries its evidence (e.g. `+4 one driver + circuit`), which the retrieval trace shows.

## 3.4 Approach 2: embedding similarity
`sentence-transformers/all-MiniLM-L6-v2` (local, CPU, free, deterministic, no API failure modes). 98 example phrasings (8–10 per intent) are embedded **once** and cached. An intent's score is its best-matching example (cosine).
- **Minimum score τ and margin δ:** best < τ or best − second < δ → rephrase. τ and δ are tuned on the dev questions only, maximising *correct − 1.5 × wrong*, because a wrong route gives a wrong answer while a rephrase only costs a turn. Values after masking: **τ = 0.20, δ = 0.02** (dev: 51 correct, 5 wrong, 4 rephrase).
- **Entity masking (improvement):** the first laptop run scored **23/60 on dev**. "Who won the 2019 German Grand Prix?" was matched to a *pit-stop* example that also said "2019 … Grand Prix": the model compared names and years, not the question. Replacing the extracted entities with placeholders ("who won the year race") in both the examples and the messages raised dev accuracy from **23/60 to 51/60**.
- **Out of scope is never decided by similarity alone:** it requires rule evidence (non-F1 or not-in-graph wording, a season after 2024) **or** the OOS examples being closest *and* no F1 entity in the message. An F1 question that lands near OOS is asked to rephrase, never refused.

## 3.5 Follow-ups
A message is a follow-up when a cached intent exists, it is not OOS by rule, it starts with a cue ("and", "what about", "same for") or is short and names a slot, and no new confident intent is found. It keeps the cached intent (and metric, unless the message names a new one, e.g. "and wins?"). All of the brief's examples pass ("And in 2020?", "What about Norris?", "2021?", "How many points did he score in 2019?"), and an OOS turn does not clear the cache.

## 3.6 Entity extraction
- **Aliases from the same CSVs the KG was built from**, so every ID matches the graph: full name, surname, `driverRef`, 3-letter code (capitals only, so "ham" ≠ HAM); team names, refs and compact aliases ("redbull", "mercedes amg"); circuit name, city, country and common names ("Interlagos" ↔ "São Paulo"); Grand Prix + year → race; years, ranges ("between 2014 and 2021", "2014-2021", "before 2020"); and, for predictions, grid and qualifying position ("starting P3", "qualified fifth").
- **Longest match first** ("Red Bull Ring" = circuit, "Red Bull" = team). When one word names a team and a driver ("Prost", "Hill"), context words decide first ("his career" → driver), then the most recently active reading.
- **Ambiguity, never guessed:** (1) keep candidates active in the question's season ("Schumacher in 2021" → Mick); (2) one candidate with ≥ 10× the race starts of every other is resolved and *stated in the trace* ("Hamilton" → Lewis, 356 starts vs Duncan Hamilton's 5); (3) otherwise ask: *"Which Schumacher do you mean: Michael Schumacher (1991-2012), Ralf Schumacher (1997-2007) or Mick Schumacher (2021-2022)?"*. The cached season disambiguates **follow-ups only**, so a new question never inherits a stale season.
- **Typos** (rapidfuzz): ≥ 88 % accepted with a note ("Hamiltn" → Hamilton); a lower band asks "Did you mean …?", with candidates limited to the question's season ("Leklerk in 2022" → Charles Leclerc, not the 1960s driver de Klerk).
- **Missing slots** → one clarifying question per slot ("Which season?"). Two derivations that are not guesses: circuit + season → that race ("Qatar 2023" → the 2023 Qatar GP); "changed teams in 2021" → 2020 → 2021. A race not held that year says so ("There was no German Grand Prix in 2023 … held 1951-2019").
- **Clarification replies** ("Michael", "the first one", "2", a misspelling) map to the chosen option.

## 3.7 Labelled test set
`eval/intent_set.csv`: **60 questions**, 4–6 per intent, including 6 OOS and 6 follow-ups (each with its previous question), phrased differently from the classifier examples (checked by a test), plus **48 questions written by two outside AI assistants** (24 each) from a prompt that described the labels and data limits but showed **none** of the rules, examples or test questions. One AI question that was word-for-word a dev question was reworded and marked.

## 3.8 Results (same 60-question set)
| Metric | Rules | Embedding |
|---|---|---|
| Accuracy | **78.3 %** (47/60) | 75.0 % (45/60) |
| Wrong intent (bad route) | **1** | 8 |
| Asked to rephrase | 12 | 7 |
| Macro-F1 | **0.851** | 0.786 |
| Metric accuracy (when the intent is right) | 0.90 | 0.90 |
| Follow-ups | 6/6 | 6/6 (2/6 before the fix in §3.10) |
| OOS recall / false OOS | 0.50 / 1 | 0.50 / 1 |
| Time per question | **~3 ms** | ~383 ms |

Confusion matrices: `eval/results/intent_confusion_rules.png`, `intent_confusion_embedding.png`.

### 3.8b Outside questions (108 = 60 Amr + 48 from two AIs), rules
| Set | First run | After the follow-up bug fix |
|---|---|---|
| All 108 | 76.9 % (83/108), 4 wrong routes, follow-ups 79 % | **77.8 %** (84/108), **3 wrong routes**, follow-ups 86 % |
| AI-1 (24) | 75.0 %, 1 wrong | 79.2 %, 0 wrong |
| AI-2 (24) | 75.0 %, 2 wrong | 75.0 %, 2 wrong |
| Amr (60) | 78.3 %, 1 wrong | 78.3 %, 1 wrong |

Outside authors score about the same as Amr's set (75–79 % vs 78 %), so the test set was not written to suit the rules. The outside set found one real bug: "and his average finish that year?" (a pronoun follow-up) was refused, because the weak OOS signal "no F1 words and no F1 entity" blocked the follow-up check. The fix: that signal no longer blocks follow-ups. Remaining wrong routes include "Would Leclerc have been a podium finisher at the 2024 Monaco GP?" → race_result (a hypothetical past prediction, genuinely ambiguous). **Embedding on the 108:** 75.9 % (82/108), **11 wrong routes**, 15 rephrase, macro-F1 0.81, follow-ups 71 %, ~0.2–1.7 s per question (laptop load varies) vs rules 77.8 %, **3 wrong routes**, macro-F1 0.85, follow-ups 86 %, ~2 ms. By author (embedding): AI-1 75.0 %, AI-2 79.2 %, Amr 75.0 %. On the larger set the gap in accuracy is small (2 points), but the gap in wrong routes is large (11 vs 3), which is the deciding criterion.


**Reading the rules result.** Dev accuracy was 100 % but test accuracy is 78 %: the rules fit their own development phrasings, which is why a separate test set is needed. The failures are mostly safe: 12 of 13 errors ask to rephrase, and only one routes wrongly ("tyre stops" refused because "tyre" is an OOS word). Weakest: season history ("swapped teams", "top of the points table"), OOS refusals ("FIFA World Cup", "restaurant in Monaco" were asked to rephrase rather than refused), race results ("chequered flag", "triumphed").

## 3.9 Deployed approach
**Deployed: the rule-based classifier** (`DEPLOYED = "rules"` in `understand.py`). It wins on every criterion: 1 wrong route vs 8, 78.3 % vs 75.0 % accuracy, macro-F1 0.85 vs 0.79, and ~3 ms vs ~383 ms. The embedding classifier's errors are the dangerous kind: it is always near *some* intent, so with a low τ it answers confidently and wrongly (e.g. "Who won the 2022 FIFA World Cup?" → constructor_performance), while the rules ask to rephrase. The embedding stays useful as a second opinion shown in `--details` and as the comparison the brief asks for. Criteria used, in order: (1) fewest wrong routes, since a wrong route gives a confidently wrong answer; (2) accuracy; (3) determinism and explainability; (4) latency. If the two are close, rules are preferred because each decision has explicit evidence and no model dependency.

## 3.10 Improvements made (issue → fix)
| Issue found | Fix | Effect |
|---|---|---|
| Embedding matched names and years, not intent | Entity masking | dev 23/60 → 51/60 |
| Embedding treated a bare "2022?" as a new question (follow-ups 2/6) | The follow-up check uses the rules' view of "does this name a new question?" for every method | embedding follow-ups 2/6 → 6/6, accuracy 68.3 % → 75.0 % |
| "first name of Leclerc" was taken as a follow-up | A follow-up may contain only the slot, filler words and metric words | demo + test |
| A pronoun follow-up ("and his average finish that year?") was refused as OOS | The weak "no F1 words" OOS signal no longer blocks follow-ups | 108-set 76.9 % → 77.8 %, follow-ups 79 % → 86 % |
| "last time Hamilton made an accident" was read as career wins | Accident / collision added to the not-in-our-intents list | demo + test |
| "When did Hamilton last win?" had no metric (read as total wins) | Metric `first_win` → `first_last_win` (first and most recent win) | demo |
| A full new question of the same type was treated as a follow-up, inheriting a stale season | A follow-up must name no question of its own | demo + tests |
| Stress wording missed by rules ("results", "topped the standings", "starts third", "Prost") | Plural forms, ordinal words, context cues | stress 15/22 → 22/22 (dev data) |
| "Villeneuve" read as the Montreal circuit | Circuit refs that are driver surnames are not aliases | test added |
| "Leklerk in 2022" suggested a 1960s driver | Typo candidates limited to the question's season | test added |
| New question reused a stale cached season | The cache disambiguates follow-ups only | test added |

## 3.11 Limitations
Rules need wording coverage (78 % on unseen phrasings). The OOS word list both misses non-F1 topics and catches F1 words ("tyre"). "Max" at the start of a sentence reads as Verstappen. A race named by place without "GP" ("the Abu Dhabi race") is not recognised as a race. Typos in lowercase words are not corrected.
