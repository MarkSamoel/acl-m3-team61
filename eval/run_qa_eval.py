"""
run_qa_eval.py - the question-answering test set through the WHOLE pipeline, stage by stage.

    .venv\\Scripts\\python eval\\run_qa_eval.py                       # retrieval stages only (no LLM)
    .venv\\Scripts\\python eval\\run_qa_eval.py --model local/Qwen/Qwen2.5-1.5B-Instruct

For every turn (conversations are replayed in order with one session each):
  route / intent / metric      vs the expected labels                   -> stage "intent"
  entities                     vs the expected names (resolved to ids)  -> stage "entity"
  rows                         vs the GOLD rows = the correct template run now with the
                               expected entities ("gold facts at evaluation time")  -> stage "query"
  answer (with --model)        correctness vs gold key values           -> stage "model misread the rows"
                               faithfulness vs the prompt context       -> stage "hallucination"
Writes eval/results/qa_eval.csv, qa_eval_summary.json and qa_error_analysis.md.
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from f1rag.config import data_dir  # noqa: E402
from f1rag.evaluation import correctness, faithfulness  # noqa: E402
from f1rag.pipeline import Session, handle  # noqa: E402
from f1rag.retrieval.db import run  # noqa: E402
from f1rag.retrieval.templates import NON_STARTS, NON_TECHNICAL, T  # noqa: E402

OUT = ROOT / "eval" / "results"


def _lookup():
    d = pd.read_csv(data_dir() / "drivers.csv")
    c = pd.read_csv(data_dir() / "constructors.csv")
    ci = pd.read_csv(data_dir() / "circuits.csv")
    r = pd.read_csv(data_dir() / "races.csv")
    return {
        "driver": {f"{x.forename} {x.surname}": int(x.driverId) for x in d.itertuples()},
        "constructor": {x.name: int(x.constructorId) for x in c.itertuples()},
        "circuit": {x.name: int(x.circuitId) for x in ci.itertuples()},
        "race": {f"{x.year} {x.name}": int(x.raceId) for x in r.itertuples()},
    }


def expected_params(exp: dict, L) -> dict:
    p = {}
    if "driver" in exp:
        p["driverId"] = L["driver"][exp["driver"]]
    if "driver2" in exp:
        p["driver2Id"] = L["driver"][exp["driver2"]]
    if "constructor" in exp:
        p["constructorId"] = L["constructor"][exp["constructor"]]
    if "circuit" in exp:
        p["circuitId"] = L["circuit"][exp["circuit"]]
    if "race" in exp:
        p["raceId"] = L["race"][exp["race"]]
    for k in ("season", "year_from", "year_to", "before_year"):
        if k in exp:
            p[k] = exp[k]
    return p


def turn_params(t) -> dict:
    e = t.entities
    if e is None:
        return {}
    p = {}
    if e.drivers:
        p["driverId"] = e.drivers[0].driverId
    if len(e.drivers) > 1:
        p["driver2Id"] = e.drivers[1].driverId
    if e.constructor:
        p["constructorId"] = e.constructor.constructorId
    if e.circuit:
        p["circuitId"] = e.circuit.circuitId
    if e.race:
        p["raceId"] = e.race.raceId
    for k in ("season", "year_from", "year_to", "before_year"):
        if getattr(e, k) is not None:
            p[k] = getattr(e, k)
    return p


def gold_rows(intent, metric, params):
    base = dict(driverId=None, driver2Id=None, constructorId=None, circuitId=None, raceId=None, season=None,
                year_from=None, year_to=None, before_year=None, before_date=None, non_starts=NON_STARTS,
                non_technical=NON_TECHNICAL)
    base.update(params)
    _, rows = run(T[intent, metric].cypher, base)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None, help="also score the LLM answer of this model id")
    ap.add_argument("--few-shot", action="store_true", default=True)
    a = ap.parse_args()
    L = _lookup()
    df = pd.read_csv(ROOT / "eval" / "qa_test_set.csv")
    out = []
    for conv, g in df.groupby("conv", sort=False):
        s = Session()
        for row in g.itertuples():
            t = handle(row.message, s, [a.model] if a.model else [], few_shot=a.few_shot, log=False,
                       call_llm=bool(a.model), use_cache=True)
            exp = json.loads(row.exp_entities) if isinstance(row.exp_entities, str) else {}
            rec = {"conv": conv, "message": row.message, "category": row.category,
                   "exp_route": row.exp_route, "route": t.route,
                   "exp_intent": row.exp_intent if isinstance(row.exp_intent, str) else "",
                   "intent": t.intent.label if t.intent and t.intent.label else "",
                   "exp_metric": row.exp_metric if isinstance(row.exp_metric, str) else "",
                   "metric": t.metric or "", "stage_failed": "", "detail": ""}
            ok_route = t.route == row.exp_route
            ok_intent = (not rec["exp_intent"]) or rec["intent"] == rec["exp_intent"]
            ok_metric = (not rec["exp_metric"]) or rec["metric"] == rec["exp_metric"]
            if not (ok_route and ok_intent and ok_metric):
                rec["stage_failed"] = "intent"
                rec["detail"] = f"route {t.route}/{row.exp_route}, intent {rec['intent']}/{rec['exp_intent']}, " \
                                f"metric {rec['metric']}/{rec['exp_metric']}"
            elif row.exp_route in ("qa", "no_data", "predict"):
                ep, tp = expected_params(exp, L), turn_params(t)
                wrong = {k: (tp.get(k), v) for k, v in ep.items() if tp.get(k) != v}
                if wrong:
                    rec["stage_failed"], rec["detail"] = "entity", f"got/expected {wrong}"
                elif row.exp_route in ("qa", "no_data"):
                    gold = gold_rows(rec["exp_intent"], rec["exp_metric"], ep)
                    got = t.retrieval.rows if t.retrieval else []
                    rec["gold_rows"] = json.dumps(gold, ensure_ascii=False)[:400]
                    if t.route == "qa" and got != gold:
                        rec["stage_failed"], rec["detail"] = "query", "rows differ from the gold template rows"
                    if t.route == "qa" and a.model and t.answers and not rec["stage_failed"]:
                        ans = t.answers[0]
                        rec["answer"], rec["api_ok"] = ans.text, ans.ok
                        if ans.ok:
                            score, miss = correctness(ans.text, t.retrieval.template_id, gold)
                            faithful, extra = faithfulness(ans.text, ans.prompt)
                            rec["correctness"], rec["faithful"] = round(score, 3), faithful
                            if score < 1:
                                rec["stage_failed"], rec["detail"] = "model misread the rows", f"missing {miss}"
                            elif not faithful:
                                rec["stage_failed"], rec["detail"] = "hallucination", f"extra {extra}"
                        else:
                            rec["detail"] = "API connection error (fallback shown)"
            rec["text"] = (t.text or "")[:200]
            out.append(rec)
            print(f"{'OK ' if not rec['stage_failed'] else 'ERR'} [{rec['category']:<13}] {row.message[:60]:<60} "
                  f"-> {t.route}/{rec['intent']}.{rec['metric']} {rec['stage_failed']} {rec['detail'][:80]}")

    res = pd.DataFrame(out)
    OUT.mkdir(parents=True, exist_ok=True)
    tag = "" if not a.model else "_" + a.model.split("/")[-1].replace(":", "_")
    res.to_csv(OUT / f"qa_eval{tag}.csv", index=False)
    n = len(res)
    summary = {
        "items": n, "model": a.model,
        "end_to_end_ok": int((res["stage_failed"] == "").sum()),
        "route_accuracy": round(float((res["route"] == res["exp_route"]).mean()), 3),
        "failures_by_stage": dict(Counter(res.loc[res["stage_failed"] != "", "stage_failed"])),
        "by_category": {c: f"{int((g['stage_failed'] == '').sum())}/{len(g)}" for c, g in res.groupby("category")},
    }
    if "correctness" in res:
        sc = res["correctness"].dropna()
        summary["answer_correctness_mean"] = round(float(sc.mean()), 3) if len(sc) else None
        summary["answer_faithful_rate"] = round(float(res["faithful"].dropna().astype(bool).mean()), 3) \
            if len(sc) else None
    (OUT / f"qa_eval_summary{tag}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    lines = ["# QA test set: error analysis by stage", "",
             f"{summary['end_to_end_ok']}/{n} turns correct end to end. Route accuracy {summary['route_accuracy']}.",
             "", "| stage | count | examples |", "|---|---|---|"]
    for stage, cnt in Counter(res.loc[res["stage_failed"] != "", "stage_failed"]).most_common():
        ex = res[res["stage_failed"] == stage].head(3)
        lines.append(f"| {stage} | {cnt} | " + "<br>".join(f"*{m}*: {d}" for m, d in zip(ex["message"], ex["detail"])) + " |")
    (OUT / f"qa_error_analysis{tag}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
