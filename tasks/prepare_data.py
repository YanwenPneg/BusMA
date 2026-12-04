"""Prepare the two Table 3 inputs that differ from their public distributions."""
import argparse
import json
from pathlib import Path


HOTPOT_SUFFIX = " Answer with a concise phrase or word only, no extra explanation, e.g.: St. Olaf College, Jimmie Ross, no"


def prepare_rows(benchmark, rows):
    if benchmark == "hotpotqa":
        for index, row in enumerate(rows):
            question = row["question"] + HOTPOT_SUFFIX
            yield {"pid": str(index), "question": question, "answer": row["answer"],
                   "image": None, "query": question}
    elif benchmark == "omni-math":
        for row in rows:
            # Preserve the literal LaTeX delimiters in the BusMA input.
            yield {**row, **{key: row[key].replace("$", "$$") for key in ("question", "query", "answer")}}
    else:
        raise ValueError(f"Unknown benchmark: {benchmark}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("benchmark", choices=("hotpotqa", "omni-math"))
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    if args.source.resolve() == args.destination.resolve():
        parser.error("Choose a separate output file to preserve the source data.")
    with args.source.open(encoding="utf-8") as source:
        prepared = list(prepare_rows(args.benchmark, json.load(source)))
    args.destination.parent.mkdir(parents=True, exist_ok=True)
    with args.destination.open("w", encoding="utf-8") as output:
        json.dump(prepared, output, ensure_ascii=False)


if __name__ == "__main__":
    main()
