"""Phase 3 on YOUR LAPTOP: download the embedding model (once), tune TAU/DELTA on the DEV
questions, and compare with the rule-based classifier on the same questions.

    python scripts/tune_embed.py

Writes src/f1rag/intents/embed_config.json (tau, delta) and eval/results/phase3_dev_compare.csv.
Uses eval/dev_questions.csv only - NEVER the final eval/intent_set.csv."""
import csv
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from f1rag.entities.extractor import extract_mentions          # noqa: E402
from f1rag.intents.embed import classify_embedding, tune_thresholds   # noqa: E402
from f1rag.intents.rules import classify_rules                 # noqa: E402

rows = list(csv.DictReader(open(ROOT / "eval" / "dev_questions.csv", encoding="utf-8")))
dev = [(r["question"], None if r["label"] == "REPHRASE" else r["label"]) for r in rows]

t0 = time.time()
print("Loading model + embedding examples (first run downloads ~90 MB)...")
cfg = tune_thresholds(dev)
print(f"Tuned in {time.time() - t0:.1f}s ->", cfg)

out = ROOT / "eval" / "results" / "phase3_dev_compare.csv"
out.parent.mkdir(parents=True, exist_ok=True)
hits = {"rules": 0, "embedding": 0}
with open(out, "w", newline="", encoding="utf-8") as fh:
    w = csv.writer(fh)
    w.writerow(["question", "gold", "rules", "embedding", "emb_score", "emb_second", "emb_reason"])
    for q, gold in dev:
        m = extract_mentions(q)
        r = classify_rules(q, m); e = classify_embedding(q, m)
        rl = None if r.needs_rephrase else r.label
        el = None if e.needs_rephrase else e.label
        hits["rules"] += rl == gold; hits["embedding"] += el == gold
        w.writerow([q, gold or "REPHRASE", rl or "REPHRASE", el or "REPHRASE",
                    f"{e.best_score:.3f}", f"{e.second}:{e.second_score:.3f}", e.reason])
        if el != gold:
            print(f"  embedding miss: {q!r} gold={gold} got={el} ({e.reason})")
n = len(dev)
print(f"\nDEV accuracy  rules {hits['rules']}/{n}   embedding {hits['embedding']}/{n}")
print("(dev only - the honest comparison is Phase 5 on eval/intent_set.csv)")
print("Saved:", out)
