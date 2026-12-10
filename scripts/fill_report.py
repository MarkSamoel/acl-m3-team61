"""
fill_report.py - write the measured result tables into report/M3_report.md (between marker comments),
so the report always shows the numbers in eval/results/*.csv.

    .venv\\Scripts\\python scripts\\fill_report.py
"""
import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "eval" / "results"
REPORT = ROOT / "report" / "M3_report.md"


def _md(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in df.itertuples(index=False):
        out.append("| " + " | ".join("" if (isinstance(v, float) and v != v) else str(v) for v in r) + " |")
    return "\n".join(out)


def llm_table() -> str:
    s = pd.read_csv(RES / "llm_comparison.csv")
    s = s[(s.prompt == "few") & (s.task == "v2")].copy()
    s["model"] = s["model"].str.replace("openrouter/", "").str.replace("local/", "")
    s = s.rename(columns={"answers": "answers (40)", "correctness_mean": "correctness",
                          "fully_correct_pct": "fully correct %", "faithful_pct": "faithful %",
                          "refusal_on_probes_pct": "refusal on 5 probes %", "latency_mean_s": "mean latency s",
                          "tokens_in_mean": "mean tokens in", "tokens_out_mean": "mean tokens out",
                          "api_errors": "API errors"})
    ex = RES / "explanation_summary.csv"
    if ex.exists():
        e = pd.read_csv(ex)
        e["model"] = e["model"].str.replace("openrouter/", "").str.replace("local/", "")
        s = s.merge(e[["model", "fidelity_mean", "causal_pct"]].rename(
            columns={"fidelity_mean": "explanation fidelity", "causal_pct": "causal wording %"}), on="model", how="left")
    s = s.drop(columns=["prompt", "task"])
    return ("Deployed prompt (few-shot, task v2), identical rows for every model:\n\n" + _md(s) +
            "\n\nExplanation fidelity and causal wording come from the 6 prediction-explanation cases (§6).")


def explain_table() -> str:
    e = pd.read_csv(RES / "explanation_eval.csv")
    e["model"] = e["model"].str.replace("openrouter/", "").str.replace("local/", "")
    t = e[["case", "overrides", "probability", "predicted", "actual_finish", "model", "fidelity_top3",
           "causal_language", "top_up", "top_down"]].copy()
    t["overrides"] = t["overrides"].replace("{}", "")
    return _md(t)


def rater_note() -> str:
    p = RES / "rater_sheet.csv"
    if not p.exists():
        return "_Run `run.bat raters` to generate the sheet._"
    r = pd.read_csv(p)
    filled = r["rater1_fluency_1to5"].notna().sum()
    auto = r.groupby("model")["causal_language_auto"].mean().mul(100).round(1)
    lines = [f"Items: {len(r)} ({r.model.nunique()} models × 40 questions). Automatic causal-language flag "
             "on grounded answers: " + ", ".join(f"{m.split('/')[-1]} {v}%" for m, v in auto.items()) + "."]
    if filled:
        g = r.groupby("model")[["rater1_fluency_1to5", "rater2_fluency_1to5"]].mean()
        g["mean of both"] = g.mean(axis=1)
        g = g.round(2).sort_values("mean of both", ascending=False).reset_index()
        g["model"] = g["model"].str.split("/").str[-1]
        lines.append("\n" + _md(g))
        a, b = r["rater1_fluency_1to5"], r["rater2_fluency_1to5"]
        both = a.notna() & b.notna()
        if both.any():
            lines.append(f"\nInter-rater agreement on {both.sum()} items: identical score on "
                         f"{(a[both] == b[both]).mean() * 100:.0f} %, never more than "
                         f"{int((a[both] - b[both]).abs().max())} point apart, Pearson r = {a[both].corr(b[both]):.2f}. "
                         f"Rater 2 was stricter on average ({b[both].mean():.2f} vs {a[both].mean():.2f}).")
    else:
        lines.append("Fluency scores: **to be filled in by the two raters** (columns `rater1_fluency_1to5`, "
                     "`rater2_fluency_1to5`), then rerun this script.")
    return "\n".join(lines)


def put(text: str, name: str, body: str) -> str:
    block = f"<!-- {name} -->\n{body}\n<!-- /{name} -->"
    if f"<!-- {name} -->" in text:
        return re.sub(rf"<!-- {name} -->.*?<!-- /{name} -->", lambda _: block, text, flags=re.S)
    return text.replace(name, block)


def main():
    s = REPORT.read_text(encoding="utf-8")
    s = put(s, "LLM_TABLE", llm_table())
    if (RES / "explanation_eval.csv").exists():
        s = put(s, "EXPLAIN_TABLE", explain_table())
    s = put(s, "RATER_NOTE", rater_note())
    REPORT.write_text(s, encoding="utf-8")
    print("report tables updated")


if __name__ == "__main__":
    sys.exit(main())
