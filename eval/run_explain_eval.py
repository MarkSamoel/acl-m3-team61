"""
run_explain_eval.py - driver-and-race explanation cases (brief 6: >= 5, incl. a predicted podium and
a predicted non-podium). For each case and model: probability, class, actual finish, the explanation,
explanation fidelity (top-3 local contributions named), causal-language flag, latency, tokens.

    .venv\\Scripts\\python eval\\run_explain_eval.py --models local/Qwen/Qwen2.5-1.5B-Instruct
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from f1rag.contracts import DriverRef, RaceRef  # noqa: E402
from f1rag.evaluation import causal_flag, explanation_fidelity, faithfulness  # noqa: E402
from f1rag.llm.answer import explain  # noqa: E402
from f1rag.prediction.features import build_features, tables  # noqa: E402
from f1rag.prediction.model import predict  # noqa: E402
from f1rag.retrieval.retrieve import pre_race_facts  # noqa: E402

OUT = ROOT / "eval" / "results"
CASES = [  # driverId, name, year, Grand Prix, user overrides (as typed in chat)
    (830, "Max Verstappen", 2023, "Bahrain Grand Prix", {}),
    (846, "Lando Norris", 2024, "Miami Grand Prix", {"grid": 5}),
    (842, "Pierre Gasly", 2023, "Monaco Grand Prix", {}),
    (844, "Charles Leclerc", 2023, "Monaco Grand Prix", {"qualifying_position": 6}),
    (1, "Lewis Hamilton", 2021, "British Grand Prix", {}),
    (4, "Fernando Alonso", 2023, "Bahrain Grand Prix", {}),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", required=True)
    a = ap.parse_args()
    races = tables()["races"]
    rows = []
    for did, name, year, gp, ov in CASES:
        r = races[(races.year == year) & (races.name == gp)].iloc[0]
        race = RaceRef(int(r.raceId), gp, year, str(r.date.date()))
        fr, info = build_features(DriverRef(did, name), race, ov)
        p = predict(fr, with_plot=False)
        facts = pre_race_facts(did, info["constructorId"], int(r.circuitId), race.date, year)
        for m in a.models.split(","):
            ans = explain(p, fr.values, fr.source, f"{name} at the {year} {gp}", facts, m, use_cache=True)
            fid, miss = explanation_fidelity(ans.text, p.top_positive + p.top_negative) if ans.ok else (None, [])
            faithful, extra = faithfulness(ans.text, ans.prompt, rounding=True) if ans.ok else (None, [])
            rows.append({"case": f"{name} {year} {gp}", "overrides": ov, "probability": round(p.probability, 3),
                         "predicted": p.predicted_class, "actual_finish": info["actual_finish"], "model": m,
                         "ok": ans.ok, "fidelity_top3": fid, "missing_top": "; ".join(miss),
                         "faithful": faithful, "extra": "; ".join(extra),
                         "causal_language": causal_flag(ans.text) if ans.ok else None,
                         "latency_s": ans.latency_s, "tokens_in": ans.tokens_in, "tokens_out": ans.tokens_out,
                         "top_up": ", ".join(f"{c.feature} +{c.prob_points}pp" for c in p.top_positive[:3]),
                         "top_down": ", ".join(f"{c.feature} {c.prob_points}pp" for c in p.top_negative[:3]),
                         "explanation": ans.text})
            print(f"{name:<16} {year} {gp:<20} p={p.probability:.3f} {p.predicted_class:<10} actual={info['actual_finish']}"
                  f" | {m.split('/')[-1][:20]:<20} ok={ans.ok} fid={fid} causal={rows[-1]['causal_language']}")
    new = pd.DataFrame(rows)
    path = OUT / "explanation_eval.csv"
    if path.exists():
        old = pd.read_csv(path)
        old = old[~old.model.isin(new.model.unique())]
        new = pd.concat([old, new], ignore_index=True)
    new.to_csv(path, index=False)
    s = new[new.ok == True].groupby("model").agg(  # noqa: E712
        cases=("case", "count"), fidelity_mean=("fidelity_top3", "mean"),
        faithful_pct=("faithful", lambda x: 100 * x.astype(bool).mean()),
        causal_pct=("causal_language", lambda x: 100 * x.astype(bool).mean()),
        latency_mean_s=("latency_s", "mean"), tokens_in_mean=("tokens_in", "mean"),
        tokens_out_mean=("tokens_out", "mean")).round(3)
    s.to_csv(OUT / "explanation_summary.csv")
    print(s.to_string())


if __name__ == "__main__":
    main()
