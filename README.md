# Pit Wall: Formula 1 Graph-RAG assistant (CSEN903 Milestone 3, Team 61)

Pit Wall answers Formula 1 questions using only facts retrieved from the Milestone 2 Neo4j knowledge graph. It also runs the Milestone 1 podium model and explains its prediction in plain language. The knowledge graph and the podium model supply the facts; the language model only turns them into sentences.

- **Report:** [`report/M3_report.md`](report/M3_report.md)
- **Member 1's part** (intent classification and entity extraction): [`README_member1.md`](README_member1.md), [`REVIEW.md`](REVIEW.md)

```
message → intent (rules) → entities + session cache → Cypher template → rows → 2 LLMs side by side → UI + log
                                  └─ podium_prediction → feature row (M1 CSVs) → saved M1 model → SHAP/LIME → LLM explanation
```

## 1. Set up (Windows, once)
1. `setup.bat` creates `.venv` inside this folder and installs the packages. Alternatively run `python -m venv .venv` and then `.venv\Scripts\pip install -r requirements.txt`.
   - For the local model on an NVIDIA GPU, also run `.venv\Scripts\pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu130`. Without a GPU the local model still runs, but takes about 40 s per answer.
2. **Data:** put the Kaggle *Formula 1 World Championship (1950-2024)* CSVs (`rohanrao/formula-1-world-championship-1950-2020`, version 24) in `data/raw/`. These are the same files Milestone 1 and Milestone 2 used.
3. **Secrets:** copy `.env.example` to `.env` and fill it in. `.env` is gitignored, and no key is ever committed.
   ```
   NEO4J_URI=neo4j+s://<id>.databases.neo4j.io   NEO4J_USERNAME=…   NEO4J_PASSWORD=…   NEO4J_DATABASE=…
   OPENROUTER_API_KEY=sk-or-…        # free models;  GROQ_API_KEY=… is also supported
   ```
4. **Knowledge graph:** `run.bat kg` loads the Milestone 2 graph with the **unchanged** `kg/Create_kg.py`. It should print `Nodes: 51113, Relationships: 163510`.
   - A free Aura instance pauses when idle. Resume it in console.neo4j.io before a demo.
5. **Podium model:** `models/` holds the saved Milestone 1 pipeline (`logistic_regression.joblib`, `metadata.json`, `shap_importance.csv`, `xai_background.joblib`). See section 4.

## 2. Run
| Command | What it does |
|---|---|
| `run.bat app` | Streamlit app at http://localhost:8501 (chat view and prediction view) |
| `run.bat test` | all automated tests (`pytest`) |
| `run.bat templates` | one question per Cypher template (40) → `eval/results/template_examples.csv` |
| `run.bat qa [--model ID]` | QA test set through the whole pipeline, with error analysis by stage |
| `run.bat llm --models IDS --prompts zero,few --task v1\|v2` | LLM comparison on identical prompts and rows (answers cached) |
| `run.bat explain --models IDS` | prediction-explanation cases |
| `run.bat raters` | qualitative sheet for two raters |
| `run.bat eval` | Member 1's intent evaluation (rules vs embedding, confusion matrices) |

Model ids:
- `openrouter/nvidia/nemotron-3-ultra-550b-a55b:free`
- `openrouter/meta/muse-ember-1.1:free`
- `local/Qwen/Qwen2.5-1.5B-Instruct`
- `local/ibm-granite/granite-3.1-2b-instruct` (local models download from Hugging Face on first use, about 3 GB and 5 GB)
- `groq/…` models, used if `GROQ_API_KEY` is set

## 3. The knowledge graph schema is unchanged
No label, relationship or property of the Milestone 2 schema was renamed, removed or added. `kg/Create_kg.py` is the Milestone 2 script as delivered; `kg/load_kg.py` only feeds it the CSV folder and the `.env` login.

```
(:Result|Qualifying|PitStop)-[:FOR_RACE]->(:Race)    (:Result|Qualifying|PitStop)-[:BY_DRIVER]->(:Driver)
(:Result|Qualifying)-[:FOR_CONSTRUCTOR]->(:Constructor)    (:Result)-[:HAS_STATUS]->(:Status)
(:Race)-[:AT_CIRCUIT]->(:Circuit)    (:Race)-[:IN_SEASON]->(:Season)
```

Data the graph does not hold, such as standings and form, is **not** added to it. Those pre-race features are computed from the CSVs (section 4).

## 4. How the pre-race features are computed
`src/f1rag/prediction/features.py` is a line-by-line port of the Milestone 1 notebook (Kaggle v13, cells 43–62 and 97–102), using the same leakage rules:
- `results` is deduplicated to one row per (raceId, driverId), preferring grid > 0 and then the lowest resultId.
- Q1 times are parsed to seconds. The verified Suzuka anomaly (race 255, driver 87) is set to missing.
- `grid`, `grid_missing`, `qualifying_position`, `q1_seconds`, `qualifying_available` and `q1_missing` come from that race's grid and qualifying.
- Driver form uses races **strictly before** the scored one: prior starts, career podium rate, podium rate over the last 5 races.
- Constructor form is aggregated at constructor-race level and then shifted, so a teammate's result in the same race is never visible.
- `driver_points_before_race` and `constructor_points_before_race` sum earlier races of the same season only.
- `year` and `round` give the race context.
- **Verified identical to M1:** 26,668 rows; train/val/test 5775/780/1359; validation threshold 0.29; F1 0.7034; global SHAP equal to 4 decimals.
- **Driver who did not enter that race ("what if"):** the same formulas run over earlier races only. The team is the one the user names, or the driver's latest team. Grid and qualifying are set to training medians and shown in **grey** as defaults.
- **Manual form:** each feature has a label, units, help text and a valid range taken from the 2006–2024 data. A missing or out-of-range value is refused with a message, and no probability is returned.

**About the model file.** The Kaggle `saved_models/` output of the M1 notebook was not available. `scripts/export_m1_model.py` re-executed the M1 training code **once, offline**, on the same CSV snapshot and checked every recorded M1 number. The application only loads `models/*.joblib` and never fits a model.

## 5. What is refused
The **out-of-scope refusal** is *"I don't have the knowledge to answer that…"*. It is shown with no retrieval trace, and the entity cache is kept. It covers:
- questions outside Formula 1 (weather, food, other sports…)
- Formula 1 facts the graph does not hold: salaries, contracts, tyres and compounds, lap-by-lap times, sprint races, weather, team radio, car specifications
- seasons after 2024 (no data) and predictions about the future championship

Other non-answers:
- **Rephrase request** when the intent is unclear.
- **Clarifying question** when a name is ambiguous ("Which Schumacher?"), may be a typo ("Did you mean Charles Leclerc?"), or a required slot is missing ("Which season?").
- **"The knowledge graph has no data for that question."** when the right template returns no rows. The language model is never asked to fill the gap.
- **"API connection error"** when a model call fails. The answer then reads the retrieved rows directly, so the facts are still shown.

## 6. Repository map
```
app/streamlit_app.py          UI: chat (2 models side by side, trace, subgraph, cache) + prediction view
src/f1rag/understand.py       Member 1 API: intent (rules deployed / embedding) + entities + clarifications
src/f1rag/pipeline.py         one turn end to end; session cache; clarification turns; JSONL turn log
src/f1rag/retrieval/          db.py (read-only Neo4j), templates.py (40 Cypher templates + 3 pre-race facts), retrieve.py
src/f1rag/llm/                providers.py (OpenRouter/Groq/local), prompts.py (persona/context/task, few-shot), answer.py
src/f1rag/prediction/         features.py (M1 features from CSVs), model.py (load M1 model, live SHAP + LIME)
src/f1rag/evaluation.py       correctness, faithfulness, refusal, explanation fidelity, causal-language flag
eval/                         test sets, evaluation scripts, results/
kg/                           Create_kg.py (M2, unchanged) + load_kg.py
models/                       saved Milestone 1 model + SHAP background
logs/turns.jsonl              every chat turn: message, intent, entities, template, Cypher, rows, prompt,
                              answer, model, latency, token counts (predictions: logs/predictions.jsonl)
```
