# Help wanted: 20 test questions (about 15 minutes)

Our intent classifier needs test questions written by someone **other than the person who wrote its rules**, so the accuracy we report is honest. Please add about **20 rows** to `intent_set_teammates.csv` and send the file back to Amr.

**Columns:** `id,question,label,metric,history,author,note`
- `id`: your initial + number, e.g. `L01` (Loay) or `K01` (Karim)
- `question`: write it **the way a fan would type it**. Vary the wording; typos are fine.
- `label`: exactly one of
  `driver_season_stats, driver_circuit_record, driver_career, constructor_performance, teammate_h2h, race_result, circuit_info, qualifying_grid, pit_stops, season_history, podium_prediction, out_of_scope`
- `metric`: optional (see `src/f1rag/intents/labels.py`); leave empty if unsure
- `history`: only for a follow-up. Put the previous question here, e.g. history `Who won the 2021 Italian GP?`, question `and 2019?`
- `author`: your name

**What each label means:**
- one driver in one season → `driver_season_stats`
- one driver at one circuit → `driver_circuit_record`
- a driver's whole career → `driver_career`
- a team's points, wins or reliability → `constructor_performance`
- two drivers compared → `teammate_h2h`
- winner, podium, fastest lap or retirements of one race → `race_result`
- facts about a track → `circuit_info`
- pole, grid, Q3 or places gained → `qualifying_grid`
- pit stops → `pit_stops`
- champion, drivers per season, team changes, races per season → `season_history`
- "predict / chances of a podium" → `podium_prediction`
- anything the F1 results graph can't answer (weather, salaries, other sports, lap times, future seasons) → `out_of_scope`

Aim for **about 2 per label**, including 2 follow-ups and 2–3 out_of_scope. **Please don't look at `examples.yaml`, `dev_questions.csv` or `intent_set.csv` first.**
