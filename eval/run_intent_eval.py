"""
run_intent_eval.py - Phase 5 (brief §1.a): accuracy + confusion matrix for each intent classifier
on the SAME labelled set.

    .\\run.bat python eval\\run_intent_eval.py                 (rules + embedding)
    .\\run.bat python eval\\run_intent_eval.py --methods rules

Inputs : eval/intent_set.csv (+ eval/intent_set_teammates.csv if it has rows)
         Follow-ups carry their previous question in `history`: it is classified first and
         its intent becomes the cached intent (exactly as in the app).
Outputs: eval/results/intent_eval_<method>.csv      per-question predictions
         eval/results/intent_confusion_<method>.png confusion matrix (rows = gold, cols = predicted,
                                                    extra column REPHRASE = asked the user to rephrase)
         eval/results/intent_eval.json              summary used in the report
Scoring: a REPHRASE on an in-scope question counts as wrong (it is safe, but not an answer);
         wrong-intent guesses are counted separately because they are worse (wrong answer).
NOTE   : this set is the TEST set - do not tune the rules or examples on it.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from f1rag.contracts import INTENTS              # noqa: E402
from f1rag.understand import classify_intent     # noqa: E402

RESULTS = ROOT / "eval" / "results"
REPHRASE = "REPHRASE"


def load_set() -> list[dict]:
    rows = list(csv.DictReader(open(ROOT / "eval" / "intent_set.csv", encoding="utf-8")))
    extra = ROOT / "eval" / "intent_set_teammates.csv"
    if extra.exists():
        rows += [r for r in csv.DictReader(open(extra, encoding="utf-8")) if r.get("question", "").strip()]
    bad = [r["id"] for r in rows if r["label"] not in INTENTS]
    if bad:
        sys.exit(f"Unknown labels in rows {bad}; use one of {INTENTS}")
    return rows


def predict(method: str, row: dict) -> tuple[str, str | None, bool, float]:
    t0 = time.perf_counter()
    cached = cached_metric = None
    if row["history"].strip():
        h = classify_intent(row["history"], method=method)
        cached, cached_metric = h.intent.label, h.metric
    d = classify_intent(row["question"], cached, cached_metric, method=method)
    ms = (time.perf_counter() - t0) * 1000
    return (d.intent.label or REPHRASE), d.metric, d.intent.is_followup, ms


def evaluate(method: str, rows: list[dict]) -> dict:
    preds = []
    for r in rows:
        label, metric, fu, ms = predict(method, r)
        preds.append({**r, "pred": label, "pred_metric": metric or "", "followup": fu, "ms": round(ms, 1)})

    n = len(preds)
    correct = sum(p["pred"] == p["label"] for p in preds)
    rephrase = sum(p["pred"] == REPHRASE for p in preds)
    wrong = n - correct - rephrase
    with_metric = [p for p in preds if p["metric"] and p["pred"] == p["label"]]
    metric_ok = sum(p["pred_metric"] == p["metric"] for p in with_metric)

    per_intent = {}
    for lab in INTENTS:
        gold = [p for p in preds if p["label"] == lab]
        predicted = [p for p in preds if p["pred"] == lab]
        tp = sum(p["pred"] == lab for p in gold)
        rec = tp / len(gold) if gold else 0.0
        prec = tp / len(predicted) if predicted else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        per_intent[lab] = {"n": len(gold), "precision": round(prec, 3), "recall": round(rec, 3), "f1": round(f1, 3)}

    RESULTS.mkdir(parents=True, exist_ok=True)
    with open(RESULTS / f"intent_eval_{method}.csv", "w", newline="", encoding="utf-8") as fh:
        cols = ["id", "question", "history", "label", "pred", "metric", "pred_metric", "followup", "ms", "author", "note"]
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader(); w.writerows(preds)
    _confusion_png(method, preds)

    oos = [p for p in preds if p["label"] == "out_of_scope"]
    in_scope = [p for p in preds if p["label"] != "out_of_scope"]
    return {
        "method": method, "n": n, "accuracy": round(correct / n, 3), "correct": correct,
        "wrong_intent": wrong, "rephrase": rephrase,
        "macro_f1": round(sum(v["f1"] for v in per_intent.values()) / len(per_intent), 3),
        "metric_accuracy_when_intent_correct": round(metric_ok / len(with_metric), 3) if with_metric else None,
        "oos_recall": round(sum(p["pred"] == "out_of_scope" for p in oos) / len(oos), 3) if oos else None,
        "false_oos_on_in_scope": sum(p["pred"] == "out_of_scope" for p in in_scope),
        "followup_accuracy": _acc([p for p in preds if p["history"].strip()]),
        # Amr's set vs questions written by people/AIs who never saw the rules
        "by_author": {a: {"n": len(ps), "accuracy": _acc(ps),
                          "wrong_intent": sum(p["pred"] not in (p["label"], REPHRASE) for p in ps)}
                      for a in sorted({p["author"] for p in preds})
                      for ps in [[p for p in preds if p["author"] == a]]},
        "mean_ms": round(sum(p["ms"] for p in preds) / n, 1),
        "per_intent": per_intent,
        "errors": [{"id": p["id"], "q": p["question"], "gold": p["label"], "pred": p["pred"]}
                   for p in preds if p["pred"] != p["label"]],
    }


def _acc(ps):
    return round(sum(p["pred"] == p["label"] for p in ps) / len(ps), 3) if ps else None


def _confusion_png(method: str, preds: list[dict]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    rows_l = list(INTENTS)
    cols_l = list(INTENTS) + [REPHRASE]
    mat = np.zeros((len(rows_l), len(cols_l)), dtype=int)
    for p in preds:
        mat[rows_l.index(p["label"]), cols_l.index(p["pred"])] += 1
    fig, ax = plt.subplots(figsize=(11, 8.5))
    ax.imshow(mat, cmap="Blues")
    short = [c.replace("_", "\n", 1) for c in cols_l]
    ax.set_xticks(range(len(cols_l)), short, rotation=90, fontsize=8)
    ax.set_yticks(range(len(rows_l)), rows_l, fontsize=8)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            if mat[i, j]:
                ax.text(j, i, mat[i, j], ha="center", va="center",
                        color="white" if mat[i, j] > mat.max() / 2 else "black", fontsize=9)
    acc = sum(mat[i, i] for i in range(len(rows_l))) / mat.sum()
    ax.set_xlabel("predicted"); ax.set_ylabel("gold")
    ax.set_title(f"Intent confusion matrix - {method} (accuracy {acc:.1%}, n={mat.sum()})")
    fig.tight_layout()
    fig.savefig(RESULTS / f"intent_confusion_{method}.png", dpi=140)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", default="rules,embedding")
    args = ap.parse_args()
    rows = load_set()
    authors = Counter(r["author"] for r in rows)
    print(f"Labelled set: {len(rows)} questions {dict(authors)}; per intent: "
          f"{dict(Counter(r['label'] for r in rows))}")
    summary = {"n": len(rows), "authors": dict(authors), "results": {}}
    for method in args.methods.split(","):
        try:
            res = evaluate(method.strip(), rows)
        except Exception as exc:                          # e.g. embedding model not available
            print(f"\n[{method}] skipped: {exc.__class__.__name__}: {exc}")
            continue
        summary["results"][method] = res
        print(f"\n[{method}] accuracy {res['accuracy']:.1%} ({res['correct']}/{res['n']}) | "
              f"wrong intent {res['wrong_intent']} | rephrase {res['rephrase']} | macro-F1 {res['macro_f1']} | "
              f"metric acc {res['metric_accuracy_when_intent_correct']} | OOS recall {res['oos_recall']} | "
              f"false OOS {res['false_oos_on_in_scope']} | follow-ups {res['followup_accuracy']} | "
              f"{res['mean_ms']} ms/question")
        print("   by author: " + " | ".join(f"{a}: {v['accuracy']:.1%} of {v['n']} (wrong {v['wrong_intent']})"
                                          for a, v in res["by_author"].items()))
        for e in res["errors"]:
            print(f"   {e['id']} gold={e['gold']:<24} pred={e['pred']:<24} {e['q']}")
    json.dump(summary, open(RESULTS / "intent_eval.json", "w"), indent=2)
    print(f"\nSaved to {RESULTS}")


if __name__ == "__main__":
    main()
