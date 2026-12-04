"""Score a BusMA GAIA validation run with the original Open Deep Research matcher."""
import argparse
import json
import sys
from collections import Counter
from contextlib import redirect_stdout
from pathlib import Path

from bus_agents.Agents.scripts.gaia_scorer import question_scorer


def score_predictions(path):
    correct = Counter()
    total = Counter()
    seen = set()
    with Path(path).open(encoding="utf-8") as records:
        for line_number, line in enumerate(records, 1):
            if not line.strip():
                continue
            record = json.loads(line)
            task_id = record["task_id"]
            if task_id in seen:
                raise ValueError(f"Duplicate GAIA task ID on line {line_number}: {task_id}")
            seen.add(task_id)
            reference = record.get("true_answer")
            if reference is None or str(reference).strip() in ("", "?"):
                raise ValueError(f"Missing reference answer on line {line_number}. Use the validation split.")
            level = str(record["task"])
            prediction = record.get("prediction")
            matched = (not record.get("error") and prediction is not None
                       and question_scorer(str(prediction), str(reference)))
            total[level] += 1
            correct[level] += int(bool(matched))
    if not total:
        raise ValueError("No validation predictions in the input file")

    def metrics(hits, count):
        return {"correct": hits, "total": count, "accuracy": round(100 * hits / count, 2)}

    return {"overall": metrics(sum(correct.values()), sum(total.values())),
            "levels": {level: metrics(correct[level], total[level]) for level in sorted(total)}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path, help="JSONL file written by bus_agents.Main_gaia")
    args = parser.parse_args()
    # Keep the original matcher's diagnostics out of machine-readable output.
    with redirect_stdout(sys.stderr):
        report = score_predictions(args.predictions)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
