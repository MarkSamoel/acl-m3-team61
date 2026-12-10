"""
make_rater_sheet.py - the qualitative sheet (brief 6): every compared model's answer to the 4
questions per question type (40 questions), with empty 1-5 fluency columns for TWO raters and an
automatic causal-language flag (raters may correct it). Prints the items and writes
eval/results/rater_sheet.csv. Scores are filled in by hand.

Fluency rubric: 5 natural and clear · 4 minor awkwardness · 3 understandable but clumsy ·
                2 hard to follow · 1 broken / unreadable.

    .venv\\Scripts\\python eval\\make_rater_sheet.py [--prompt few --task v2]
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from f1rag.evaluation import causal_flag  # noqa: E402

OUT = ROOT / "eval" / "results"


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")   # Windows console: model text has non-ASCII dashes
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt", default="few")
    ap.add_argument("--task", default="v2")
    a = ap.parse_args()
    ans = pd.read_csv(OUT / "llm_answers.csv")
    ans = ans[(ans.kind == "q") & (ans.prompt == a.prompt) & (ans.task == a.task)]
    ex = pd.read_csv(OUT / "template_examples.csv")[["intent", "metric", "question"]]
    sheet = ex.merge(ans[["question", "model", "ok", "answer"]], on="question", how="left")
    sheet["causal_language_auto"] = sheet["answer"].fillna("").map(causal_flag)
    sheet["rater1_fluency_1to5"] = ""
    sheet["rater2_fluency_1to5"] = ""
    sheet["rater_causal_flag"] = ""
    sheet.insert(0, "item", range(1, len(sheet) + 1))
    sheet.to_csv(OUT / "rater_sheet.csv", index=False)
    for r in sheet.itertuples():
        print(f"[{r.item}] {r.intent}.{r.metric} | {r.model}\n  Q: {r.question}\n  A: {r.answer}\n"
              f"  fluency R1: __  R2: __   causal (auto={r.causal_language_auto}): __\n")
    print(f"{len(sheet)} items -> {OUT / 'rater_sheet.csv'}")


if __name__ == "__main__":
    main()
