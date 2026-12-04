"""Open the bundled GPQA input or convert a separate HotpotQA or Omni-MATH source."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile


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
    benchmarks = parser.add_subparsers(dest="benchmark", required=True)
    gpqa = benchmarks.add_parser("gpqa", help="Unpack the bundled research input")
    gpqa.add_argument("--data-dir", type=Path, default=Path("tasks/gpqa/data"))
    for name in ("hotpotqa", "omni-math"):
        convert = benchmarks.add_parser(name)
        convert.add_argument("source", type=Path)
        convert.add_argument("destination", type=Path)
    args = parser.parse_args()
    if args.benchmark == "gpqa":
        with ZipFile(args.data_dir / "data.zip") as archive:
            data = archive.read("data.json", pwd=b"deserted-untie-orchid")
        destination = args.data_dir / "data.json"
        if destination.exists():
            if destination.read_bytes() != data:
                parser.error(f"{destination} already contains a different dataset.")
        else:
            with TemporaryDirectory(dir=args.data_dir) as temporary:
                unpacked = Path(temporary) / "data.json"
                unpacked.write_bytes(data)
                unpacked.replace(destination)
        print(destination)
        return
    if args.source.resolve() == args.destination.resolve():
        parser.error("Choose a separate output file to preserve the source data.")
    with args.source.open(encoding="utf-8") as source:
        prepared = list(prepare_rows(args.benchmark, json.load(source)))
    args.destination.parent.mkdir(parents=True, exist_ok=True)
    with args.destination.open("w", encoding="utf-8") as output:
        json.dump(prepared, output, ensure_ascii=False)


if __name__ == "__main__":
    main()
