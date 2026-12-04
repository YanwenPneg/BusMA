"""Run the DeepResearch team on a GAIA split."""
import argparse
import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import datasets
from dotenv import load_dotenv
from huggingface_hub import snapshot_download
from tqdm import tqdm

from busma.teams.deep_research.team import run_multi_agent_system

load_dotenv()

_APPEND_LOCK = threading.Lock()


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--concurrency", type=int, default=8)
    p.add_argument("--run-name", type=str, default="busma-gaia-4")
    p.add_argument("--set-to-run", type=str, default="validation", choices=["validation", "test"])
    p.add_argument("--data-dir", type=Path, help="Read an existing GAIA snapshot locally, e.g. data/gaia.")
    p.add_argument("--use-raw-dataset", action="store_true")
    p.add_argument("--debug", action="store_true")
    p.add_argument("--year", type=str, default="2023")
    p.add_argument("--original-tools", action="store_true", help="Use the historical worker tool lists.")
    return p.parse_args()


def _ensure_gaia_local(use_raw: bool) -> Path:
    local_dir = Path("data/gaia-raw" if use_raw else "data/gaia").resolve()
    local_dir.mkdir(parents=True, exist_ok=True)
    repo_id = "gaia-benchmark/GAIA" if use_raw else "smolagents/GAIA-annotated"
    dst = snapshot_download(
        repo_id=repo_id,
        repo_type="dataset",
        local_dir=str(local_dir),
        token=os.getenv("HF_TOKEN"),
        ignore_patterns=[".gitattributes", "README.md"],
    )
    base = Path(dst).resolve()
    print(f"[GAIA] downloaded to: {base}")
    return base


def load_gaia_dataset(use_raw_dataset: bool, set_to_run: str, year: str,
                      data_dir: Optional[Path] = None) -> datasets.Dataset:
    base = Path(data_dir or ("data/gaia-raw" if use_raw_dataset else "data/gaia")).resolve()
    split_dir = base / year / set_to_run
    if data_dir is None and not any((split_dir / name).is_file()
                                    for name in ("metadata.jsonl", "metadata.parquet")):
        split_dir = _ensure_gaia_local(use_raw_dataset) / year / set_to_run
    metadata = split_dir / "metadata.jsonl"
    if metadata.is_file():
        with metadata.open(encoding="utf-8") as records:
            rows = [json.loads(line) for line in records if line.strip()]
    elif metadata.with_suffix(".parquet").is_file():
        rows = datasets.Dataset.from_parquet(str(metadata.with_suffix(".parquet"))).to_list()
    else:
        raise FileNotFoundError(f"Expected metadata.jsonl or metadata.parquet in {split_dir}")

    for row in rows:
        name = (row.get("file_name") or "").strip()
        attachment = (split_dir / name).resolve() if name else None
        if attachment and (not attachment.is_relative_to(split_dir) or not attachment.is_file()):
            raise FileNotFoundError(f"Invalid or missing GAIA attachment for task {row['task_id']}: {name}")
        row["file_name"] = str(attachment) if attachment else None
        row["file_path"] = row["file_name"] or ""
        row["task"] = str(row.pop("Level"))
        row["question"] = row.pop("Question")
        row["true_answer"] = row.pop("Final answer")
    return datasets.Dataset.from_list(rows)


def _append_jsonl(path: Path, obj: Dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(obj, ensure_ascii=False)
    with _APPEND_LOCK:
        with path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")


def _load_done_questions(path: Path) -> set:
    done = set()
    if not path.exists():
        return done
    try:
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                key = rec.get("task_id") or rec.get("question")
                if key:
                    done.add(str(key))
    except Exception:
        pass
    return done


def _augment_question(q: str, file_name: Optional[str]) -> str:
    if file_name:
        return (
            f"{q}\n\n"
            f"You may need the attached resource located at this absolute path:\n"
            f"{file_name}\n"
            f"Use it if relevant to derive the final answer."
        )
    return q


def _maybe_image(path: Optional[str]) -> Optional[str]:
    if not path:
        return None
    ext = Path(path).suffix.lower()
    if ext in {".png", ".jpg", ".jpeg", ".bmp", ".webp"} and Path(path).exists():
        return path
    return None


def answer_one(example: Dict, debug: bool, original_tools: bool = False) -> Dict:
    q = str(example.get("question", "")).strip()
    file_name = example.get("file_name") or ""
    aug_q = _augment_question(q, file_name if file_name else None)
    img_path = _maybe_image(file_name)

    start = datetime.now().isoformat(timespec="seconds")
    err = None
    pred = ""
    try:
        pred = run_multi_agent_system(aug_q, image_path=img_path, debug_mode=debug, original_tools=original_tools)
    except Exception as e:
        err = repr(e)
    end = datetime.now().isoformat(timespec="seconds")

    return {
        "task_id": example.get("task_id"),
        "question": q,
        "file_name": file_name or None,
        "prediction": pred,
        "true_answer": example.get("true_answer"),
        "task": example.get("task"),
        "error": err,
        "start_time": start,
        "end_time": end,
    }


def main():
    args = parse_args()

    eval_ds = load_gaia_dataset(args.use_raw_dataset, args.set_to_run, args.year, args.data_dir)
    answers_file = Path(f"output/{args.set_to_run}/{args.run_name}.jsonl")
    done = _load_done_questions(answers_file)

    to_run: List[Dict] = []
    for rec in eval_ds.to_list():
        key = rec.get("task_id") or rec.get("question")
        if key is None or str(key) not in done:
            to_run.append(rec)

    if not to_run:
        print("No pending items.")
        return

    with ThreadPoolExecutor(max_workers=args.concurrency) as exe:
        futures = [exe.submit(answer_one, ex, args.debug, args.original_tools) for ex in to_run]
        for fut in tqdm(as_completed(futures), total=len(futures), desc="Processing"):
            res = fut.result()
            out = {
                "task_id": res["task_id"],
                "question": res["question"],
                "file_name": res["file_name"],
                "prediction": res["prediction"],
                "true_answer": res["true_answer"],
                "task": res["task"],
                "error": res["error"],
                "start_time": res["start_time"],
                "end_time": res["end_time"],
            }
            _append_jsonl(answers_file, out)

    print("All tasks processed.")


if __name__ == "__main__":
    main()
