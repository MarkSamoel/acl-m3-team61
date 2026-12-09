"""
check_templates.py - run one real question per (intent, metric) through the whole front half of
the pipeline: Member 1's intent + entities -> check_required -> Cypher template -> rows.

    .venv\\Scripts\\python scripts\\check_templates.py          -> table + eval/results/template_examples.csv
Used for the report's "question types and examples" table and as a smoke test of all 40 templates.
"""
import csv
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from f1rag.retrieval.retrieve import retrieve  # noqa: E402
from f1rag.understand import check_required, classify_intent, extract_entities  # noqa: E402

EXAMPLES = [
    ("driver_season_stats", "points", "How many points did Norris score in 2023?"),
    ("driver_season_stats", "wins", "How many races did Verstappen win in 2022?"),
    ("driver_season_stats", "podiums", "How many podiums did Leclerc get in 2022?"),
    ("driver_season_stats", "avg_finish", "What was Russell's average finishing position in 2023?"),
    ("driver_circuit_record", "wins", "How many wins did Hamilton have at Silverstone before 2020?"),
    ("driver_circuit_record", "podiums", "How many podiums has Alonso got at Monaco?"),
    ("driver_circuit_record", "starts", "How many times has Vettel raced at Suzuka?"),
    ("driver_circuit_record", "avg_finish", "What is Bottas's average finish at Monza?"),
    ("driver_career", "wins", "How many career wins does Fernando Alonso have?"),
    ("driver_career", "poles", "How many pole positions did Ayrton Senna get in his career?"),
    ("driver_career", "podiums", "How many podiums did Kimi Raikkonen score in his career?"),
    ("driver_career", "first_last_win", "When was Sebastian Vettel's first and last win?"),
    ("constructor_performance", "points", "How many points did Ferrari score in 2022?"),
    ("constructor_performance", "wins", "How many races did Mercedes win between 2014 and 2020?"),
    ("constructor_performance", "reliability", "How reliable was Williams between 2014 and 2021?"),
    ("constructor_performance", "podiums", "How many podiums did McLaren get in 2024?"),
    ("teammate_h2h", "finished_ahead", "Who finished ahead more often, Norris or Ricciardo at McLaren?"),
    ("teammate_h2h", "outqualified", "Who outqualified who more, Hamilton or Bottas?"),
    ("teammate_h2h", "shared_races", "How many races were Leclerc and Sainz teammates?"),
    ("teammate_h2h", "points", "Compare points scored by Max Verstappen and Perez as teammates"),
    ("race_result", "winner", "Who won the 2019 German Grand Prix?"),
    ("race_result", "podium", "Who was on the podium at the 2021 Abu Dhabi Grand Prix?"),
    ("race_result", "fastest_lap", "Who set the fastest lap at the 2023 British Grand Prix?"),
    ("race_result", "dnfs", "Who retired from the 2022 Bahrain Grand Prix?"),
    ("circuit_info", "location", "Where is the Interlagos circuit located?"),
    ("circuit_info", "races_held", "How many races have been held at Spa?"),
    ("circuit_info", "first_last_year", "When was the first race at Suzuka?"),
    ("circuit_info", "most_wins", "Which driver has won the most at Monza?"),
    ("qualifying_grid", "pole", "Who took pole at the 2021 Monaco Grand Prix?"),
    ("qualifying_grid", "grid_gain", "Which driver gained the most places from the grid at Monza in 2021?"),
    ("qualifying_grid", "q3_appearances", "How many times did Albon reach Q3 in 2023?"),
    ("qualifying_grid", "pole_count", "How many poles did Leclerc get in 2022?"),
    ("pit_stops", "fastest_stop", "What was the fastest pit stop at the 2023 Qatar Grand Prix?"),
    ("pit_stops", "avg_stops", "How many pit stops per driver on average at the 2022 Hungarian Grand Prix?"),
    ("pit_stops", "driver_stops", "How many pit stops did Hamilton make at the 2021 British Grand Prix?"),
    ("pit_stops", "team_avg", "Which team had the quickest average pit stops at the 2023 Dutch Grand Prix?"),
    ("season_history", "points_leader", "Who led the championship points in 2016?"),
    ("season_history", "drivers_count", "How many drivers raced in the 2020 season?"),
    ("season_history", "team_changes", "Which drivers changed teams between 2020 and 2021?"),
    ("season_history", "races_count", "How many races were there in 2023?"),
]


def main():
    out, ok = [], 0
    for intent, metric, q in EXAMPLES:
        d = classify_intent(q)
        res = extract_entities(q)
        ent = res.entities
        status, answer, n, ms = "", "", 0, 0
        if d.intent.label != intent or (d.metric or "") != metric:
            status = f"ROUTED {d.intent.label}.{d.metric}"
        elif res.clarification:
            status = f"CLARIFY {res.clarification.question}"
        elif (ask := check_required(intent, metric, ent)):
            status = f"MISSING {ask.question}"
        else:
            t = time.time()
            r = retrieve(intent, metric, ent)
            ms = int((time.time() - t) * 1000)
            n, answer = len(r.rows), r.fallback_text
            status = "EMPTY" if r.empty else ("OK graph" if r.is_graph else "OK")
            ok += not r.empty
        print(f"{status:<10} {intent}.{metric:<15} {ms:>5}ms | {q}\n           -> {answer[:220]}")
        out.append({"intent": intent, "metric": metric, "question": q, "status": status,
                    "rows": n, "result": answer})
    path = ROOT / "eval" / "results" / "template_examples.csv"
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    print(f"\n{ok}/{len(EXAMPLES)} templates returned data -> {path}")


if __name__ == "__main__":
    main()
