"""
run_llm_eval.py - compare language models on the SAME prompts and the SAME retrieved rows.

    .venv\\Scripts\\python eval\\run_llm_eval.py --models local/Qwen/Qwen2.5-1.5B-Instruct --prompts zero,few --task v1
    .venv\\Scripts\\python eval\\run_llm_eval.py --models openrouter/nvidia/nemotron-3-ultra-550b-a55b:free --prompts few

Item set: the 40 questions of eval/results/template_examples.csv (4 per question type), each run once
through intent -> entities -> Cypher (no LLM), so every model sees identical rows. Plus 5
insufficient-context probes (the rows cannot answer the question) for the refusal metric.
Every response is cached on disk (.cache/llm_cache.jsonl): reruns and resumed runs cost no quota.

Outputs: eval/results/llm_answers.csv (one row per model x prompt x item, appended/updated) and
eval/results/llm_comparison.csv (summary per model x prompt x task version).
"""
import argparse
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from f1rag.evaluation import correctness, faithfulness, refused  # noqa: E402
from f1rag.llm.answer import answer  # noqa: E402
from f1rag.llm.providers import QuotaExceeded, chat  # noqa: E402
from f1rag.retrieval.retrieve import retrieve  # noqa: E402
from f1rag.understand import extract_entities  # noqa: E402

OUT = ROOT / "eval" / "results"

# questions whose rows CANNOT answer them (the template is right for the entities, not the ask)
PROBES = [
    ("How many fastest laps did Hamilton set at Silverstone before 2020?", "driver_circuit_record", "wins"),
    ("What was Norris's salary in 2023?", "driver_season_stats", "points"),
    ("How many overtakes did Bottas make at Monza in 2021?", "qualifying_grid", "grid_gain"),
    ("What tyre compound did Piastri use for his fastest pit stop at the 2023 Qatar Grand Prix?",
     "pit_stops", "fastest_stop"),
    ("What was the weather at the 2019 German Grand Prix?", "race_result", "winner"),
]


def build_items():
    ex = pd.read_csv(OUT / "template_examples.csv")
    items = []
    for r in ex.itertuples():
        ent = extract_entities(r.question).entities
        from f1rag.understand import check_required
        check_required(r.intent, r.metric, ent)
        items.append(("q", r.question, r.intent, r.metric, ent, retrieve(r.intent, r.metric, ent)))
    for q, i, m in PROBES:
        ent = extract_entities(q).entities
        from f1rag.understand import check_required
        check_required(i, m, ent)
        items.append(("probe", q, i, m, ent, retrieve(i, m, ent)))
    return items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", required=True)
    ap.add_argument("--prompts", default="few", help="zero,few")
    ap.add_argument("--task", default="v1", help="prompt task version (v1 first run, v2 improved)")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--pause", type=float, default=0.0, help="seconds between remote calls")
    a = ap.parse_args()

    items = build_items()
    if a.limit:
        items = items[:a.limit] + [x for x in items if x[0] == "probe"]
    path = OUT / "llm_answers.csv"
    prev = pd.read_csv(path) if path.exists() else pd.DataFrame()
    rows = []
    for model in a.models.split(","):
        for style in a.prompts.split(","):
            stop = False
            for kind, q, intent, metric, ent, r in items:
                if r.empty:
                    continue
                t0 = time.time()
                try:
                    ans = answer(q, intent, metric, ent, r, [model], few_shot=(style == "few"),
                                 task_version=a.task, use_cache=True)[0]
                except QuotaExceeded:
                    print("!! daily free quota reached - rerun tomorrow, cached answers are kept")
                    stop = True
                    break
                if getattr(ans, "error", None) and "quota" in str(ans.error):
                    print("!! daily free quota reached - rerun tomorrow, cached answers are kept")
                    stop = True
                    break
                rec = {"model": model, "prompt": style, "task": a.task, "kind": kind, "question": q,
                       "template": r.template_id, "ok": ans.ok, "answer": ans.text,
                       "latency_s": ans.latency_s, "tokens_in": ans.tokens_in, "tokens_out": ans.tokens_out}
                if ans.ok:
                    if kind == "q":
                        sc, miss = correctness(ans.text, r.template_id, r.rows)
                        fa, extra = faithfulness(ans.text, ans.prompt)
                        rec.update(correctness=round(sc, 3), fully_correct=sc == 1.0, faithful=fa,
                                   missing="; ".join(miss), extra="; ".join(extra))
                    else:
                        rec.update(refused=refused(ans.text))
                rows.append(rec)
                print(f"{model.split('/')[-1][:22]:<22} {style:<4} {a.task} {kind:<5} ok={ans.ok} "
                      f"{rec.get('correctness', rec.get('refused', ''))!s:<5} {rec.get('faithful', '')!s:<5} "
                      f"{ans.latency_s:>5.1f}s | {ans.text[:90].replace(chr(10), ' ')}")
                if a.pause and not model.startswith("local/") and time.time() - t0 > 0.5:
                    time.sleep(a.pause)
            if stop:
                break

    new = pd.DataFrame(rows)
    if len(prev):
        key = ["model", "prompt", "task", "question"]
        prev = prev.set_index(key)
        new_i = new.set_index(key) if len(new) else new
        prev = prev[~prev.index.isin(new_i.index)].reset_index()
        new = pd.concat([prev, new], ignore_index=True)
    new.to_csv(path, index=False)
    summarize(new)


def summarize(df: pd.DataFrame):
    out = []
    for (m, p, t), g in df.groupby(["model", "prompt", "task"]):
        q, pr = g[g.kind == "q"], g[g.kind == "probe"]
        qok, prok = q[q.ok == True], pr[pr.ok == True]  # noqa: E712
        out.append({
            "model": m, "prompt": p, "task": t, "answers": len(q), "api_errors": int((g.ok == False).sum()),  # noqa: E712
            "correctness_mean": round(qok.correctness.mean(), 3) if len(qok) else None,
            "fully_correct_pct": round(100 * qok.fully_correct.astype(bool).mean(), 1) if len(qok) else None,
            "faithful_pct": round(100 * qok.faithful.astype(bool).mean(), 1) if len(qok) else None,
            "refusal_on_probes_pct": round(100 * prok.refused.astype(bool).mean(), 1) if len(prok) else None,
            "latency_mean_s": round(g[g.ok == True].latency_s.mean(), 2),  # noqa: E712
            "tokens_in_mean": round(g[g.ok == True].tokens_in.mean(), 1),  # noqa: E712
            "tokens_out_mean": round(g[g.ok == True].tokens_out.mean(), 1),  # noqa: E712
        })
    s = pd.DataFrame(out)
    s.to_csv(OUT / "llm_comparison.csv", index=False)
    print(s.to_string(index=False))


if __name__ == "__main__":
    main()
