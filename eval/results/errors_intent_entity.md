# Intent and entity failures for the error analysis (Member 1 → Mark)

Source: `eval/results/intent_eval_rules.csv`, first official run on the 60-question test set (4 Dec). Stage = **intent** or **entity**.

| ID | Question | Gold | Predicted | Stage | Why it failed | Safe? |
|---|---|---|---|---|---|---|
| A11 | Ayrton Senna's lifetime pole positions | driver_career | REPHRASE | intent | 'lifetime pole positions': 'lifetime' isn't a career word | Yes: asked to rephrase |
| A23 | Which driver took the chequered flag first at the 2012 European Grand Prix? | race_result | REPHRASE | intent | 'took the chequered flag first' is not in the race-result wording | Yes: asked to rephrase |
| A27 | Who triumphed in the 2010 Abu Dhabi race? | race_result | REPHRASE | intent + entity | 'the 2010 Abu Dhabi race' has no 'GP', so no race entity was found and the rules saw only a circuit | Yes: asked to rephrase |
| A30 | When did Formula 1 first visit Sakhir? | circuit_info | REPHRASE | intent | 'first visit Sakhir': 'visit' isn't circuit wording | Yes: asked to rephrase |
| A38 | How many pit stops did Russell make at the 2022 Silverstone race? | pit_stops | REPHRASE | intent | 'how many pit stops did Russell make…': pit wording 4 vs driver/circuit shape, margin too small | Yes: asked to rephrase |
| A39 | Average number of tyre stops per car at the 2023 Monaco GP | pit_stops | out_of_scope | intent | 'tyre' is in the out-of-scope word list, so a pit-stop question was refused | No: wrong route (refusal) |
| A42 | How many different drivers started a race in 1998? | season_history | REPHRASE | intent | 'different drivers started a race' was not recognised | Yes: asked to rephrase |
| A43 | Who swapped teams going from 2023 into 2024? | season_history | REPHRASE | intent | 'swapped teams' was not in the team-change wording | Yes: asked to rephrase |
| A45 | Who finished top of the points table in 1994? | season_history | REPHRASE | intent | 'top of the points table' was not recognised | Yes: asked to rephrase |
| A48 | Do you think Russell gets a podium at the 2024 Las Vegas GP from pole? | podium_prediction | REPHRASE | intent | 'Do you think … gets a podium' isn't prediction wording | Yes: asked to rephrase |
| A50 | What is the best restaurant in Monaco? | out_of_scope | REPHRASE | intent | 'restaurant' isn't in the non-F1 list, and Monaco is a circuit | Yes: asked to rephrase, but should refuse |
| A51 | Who won the 2022 FIFA World Cup? | out_of_scope | REPHRASE | intent | 'FIFA World Cup' isn't in the non-F1 list, and 'won' looks like F1 wording | Yes: asked to rephrase, but should refuse |
| A52 | How fast does Verstappen's car go on the straights? | out_of_scope | REPHRASE | intent | car speed isn't in the graph, but 'how fast… car' isn't in the OOS list | Yes: asked to rephrase, but should refuse |

**Entity-stage examples found during development** (fixed, kept for the report):
- 'Hill won at Spa' → the 1975 Hill *team* instead of the drivers. Fixed: context words, then the most recently active reading.
- 'Villeneuve' → the Montreal circuit (its internal ref is `villeneuve`). Fixed: a circuit ref that is also a driver surname is not an alias.
- 'Leklerk in 2022' → 'Did you mean Peter de Klerk?' (1960s). Fixed: typo candidates are limited to the question's season.
- A new question reused a stale cached season → silently picked Mick Schumacher. Fixed: the cache disambiguates follow-ups only.
