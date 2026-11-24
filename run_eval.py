"""Run the RAG chatbot over the test set and score it with Ragas.

Usage:
    python run_eval.py            # print scores, save results/ragas_results.csv
    python run_eval.py --check    # also exit with code 1 if any average is below its threshold
"""

import argparse
import asyncio
import csv
import json
import sys
from pathlib import Path

from app.rag_bot import ask
from evals.metrics import THRESHOLDS, build_metrics, score_sample

ROOT = Path(__file__).parent
TESTSET = ROOT / "data" / "testset.json"
RESULTS = ROOT / "results" / "ragas_results.csv"


async def main(check: bool) -> int:
    samples = json.loads(TESTSET.read_text())
    metrics = build_metrics()
    rows = []

    for i, sample in enumerate(samples, 1):
        print(f"[{i}/{len(samples)}] {sample['user_input']}")
        result = ask(sample["user_input"])
        scores = await score_sample(
            metrics,
            user_input=sample["user_input"],
            response=result.response,
            retrieved_contexts=result.retrieved_contexts,
            reference=sample["reference"],
        )
        rows.append({**sample, "response": result.response,
                     "retrieved_contexts": " | ".join(result.retrieved_contexts), **scores})
        print("    " + "  ".join(f"{k}={v:.2f}" for k, v in scores.items()))

    RESULTS.parent.mkdir(exist_ok=True)
    with RESULTS.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    print("\n=== Average scores ===")
    failed = []
    for name, threshold in THRESHOLDS.items():
        avg = sum(r[name] for r in rows) / len(rows)
        ok = avg >= threshold
        failed += [] if ok else [name]
        print(f"{name:<22} {avg:.2f}  (threshold {threshold:.2f})  {'PASS' if ok else 'FAIL'}")
    print(f"\nPer-question results saved to {RESULTS.relative_to(ROOT)}")

    if check and failed:
        print(f"\nBelow threshold: {', '.join(failed)}")
        return 1
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true", help="fail if any metric is below its threshold")
    sys.exit(asyncio.run(main(parser.parse_args().check)))
