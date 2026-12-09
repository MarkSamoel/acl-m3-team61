# Member 1: Intent Classification and Entity Extraction (Amr)

**Start with `REVIEW.md`**: what was installed, each phase, the tests, what to run and why.

ACL Milestone 3, Team 61. Owns brief §1.a (intent classification) and the extraction part of §1.b (entities).
Plan: `../07_Amr_Member1_Phase_Plan.md` · Brief: `../02_Member1_Intent_Entities.md` · Progress: `PHASE_LOG.md`

## Where the work lives
1. **The final home is the team GitHub repo**, branch `feature/intent-entities` → PR into `Milestone3` (by Mon 7 Dec, 23:59).
2. **Until then, and while building, it lives here:** `E:\El Gam3a\Semester 9\ACL 9TH\M3\Member1_Intent_Entities`. This folder uses **exactly the repo layout**, so moving it is a straight copy of `src/`, `tests/` and `eval/` into the repo root. Nothing gets renamed.
3. **Data** stays out of git: `data/raw/` holds the 5 CSVs this part needs (drivers, constructors, circuits, races, results). They're copied from the M2 snapshot, the same files `Create_kg.py` loads, so every ID matches the graph. To use another folder, set `F1_DATA_DIR`.
4. **Python environment on E:** (not C:).

```
Member1_Intent_Entities/
├─ src/f1rag/
│  ├─ understand.py           PUBLIC API for the pipeline: classify_intent, extract_entities,
│  │                          check_required, answer_clarification              [Phase 4]
│  ├─ contracts.py            shared team interface (copy of M3/starter, do not edit alone)
│  ├─ intents/labels.py       12 intents, 4 metrics each, required slots      [Phase 0]
│  ├─ intents/rules.py        rule-based classifier                            [Phase 2]
│  ├─ intents/embed.py        embedding classifier + τ/δ                       [Phase 3]
│  ├─ intents/followup.py     follow-up detection                              [Phase 4]
│  ├─ entities/normalize.py   accent/case/punctuation normalisation           [Phase 1]
│  ├─ entities/aliases.py     alias tables from the CSVs                       [Phase 1]
│  ├─ entities/extractor.py   mentions → IDs, years, ranges, grid/quali       [Phase 1]
│  └─ entities/resolver.py    ambiguity, typos, missing slots → Clarification [Phase 4]
├─ eval/                      intent_set.csv, run_intent_eval.py, results/     [Phase 5]
├─ tests/                     pytest checks per phase
└─ data/raw/                  CSVs (gitignored)
```

## Open, see and test it (Windows), see also `SETUP.md`

### 1. Open the project
**VS Code:** *File → Open Folder…* → this folder (`…\M3\Member1_Intent_Entities`), then *Terminal → New Terminal*.
Where to look first: `PHASE_LOG.md` (progress) → `src/f1rag/entities/extractor.py` → `src/f1rag/intents/rules.py` → `src/f1rag/intents/embed.py`.

### 2. Set up (once): double-click `setup.bat`
Or in the terminal: `.\setup.bat`. It creates `.venv` **inside this folder** (same drive as the project, so on E: for Amr), installs the packages, keeps every download cache in `.cache\` here, downloads the embedding model, and runs the tests. It uses `uv` if installed, otherwise any Python 3.10–3.13, and tells you what to install if neither exists. Running it again is safe.

### 3. Use it (no activation needed)
```powershell
.\run.bat test               # all tests      (.\run.bat test -k rules  -> one part)
.\run.bat try                # type F1 questions, plain-English output
.\run.bat try --details      # + scores, rule evidence, embedding's view
.\run.bat try --no-embed     # same without the embedding model
.\run.bat tune               # Phase 3: tune tau/delta, compare rules vs embedding
.\run.bat eval               # Phase 5: both classifiers on the 60-question test set
.\run.bat all                # test -> tune -> eval
```
VS Code interpreter (for the editor only): *Ctrl+Shift+P → Python: Select Interpreter* → `.venv\Scripts\python.exe`.

### 4. What you should see
- `test` → all tests pass (117 with the embedding model downloaded).
- `try` → for *Who won the 2019 German Grand Prix?*: race id 1020, `RULES: race_result metric=winner`.
- `tune` → the tuned `tau`/`delta` and rules vs embedding dev accuracy. These are written to `src/f1rag/intents/embed_config.json` and `eval/results/phase3_dev_compare.csv`.
